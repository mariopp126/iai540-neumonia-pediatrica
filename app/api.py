"""Prototipo FastAPI RESTful para apoyo al triaje pediátrico usando el modelo ONNX.

ADVERTENCIA CLÍNICA: Herramienta experimental de apoyo a la decisión (Human-in-the-Loop).
No sustituye el criterio ni el diagnóstico de un médico radiólogo calificado.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # Permite importar la app aunque onnxruntime aún no esté instalado

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}
IMAGE_SIZE = (224, 224)

CLINICAL_WARNING = (
    "AVISO: Resultado experimental de apoyo al triaje (Human-in-the-Loop). "
    "No constituye un diagnóstico médico autónomo. Toda imagen debe ser "
    "revisada por un médico radiólogo calificado."
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_runtime_metadata()
    yield


app = FastAPI(
    title="IAI 540 — API de Triaje Asistido de Neumonía Pediátrica",
    version="1.0.0-prototype",
    description="Microservicio RESTful interoperable basado en ONNX Runtime con supervisión humana obligatoria.",
    lifespan=lifespan,
)

_STATE: Dict = {
    "session": None,
    "input_name": None,
    "architecture": os.getenv("MODEL_ARCH", "pending"),
    "clinical_threshold": float(os.getenv("CLINICAL_THRESHOLD", "0.5")),
    "model_version": os.getenv("MODEL_VERSION", "unloaded"),
}


def _load_runtime_metadata() -> None:
    bench_path = METRICS_DIR / "onnx_benchmark.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        _STATE["architecture"] = bench["winner_arch"]
        _STATE["clinical_threshold"] = float(bench["clinical_threshold"])
        onnx_file = Path(bench["export_info"]["onnx_path"])
        if not onnx_file.exists():
            onnx_file = MODELS_DIR / f"{_STATE['architecture']}_stage2_best.onnx"
        _STATE["model_version"] = onnx_file.name
        if ort is not None and onnx_file.exists():
            _STATE["session"] = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            _STATE["input_name"] = _STATE["session"].get_inputs()[0].name


def _anonymize_image_bytes(raw_bytes: bytes) -> tuple[Image.Image, str]:
    """
    Hook básico de anonimización/desidentificación:
    1) Re-codifica los píxeles ignorando metadatos EXIF/comentarios.
    2) Genera hash SHA-256 truncado para trazabilidad sin exponer identificadores personales.
    Nota: En producción hospitalaria integrar con gateway DICOM (ej. pynetdicom / Orthanc)
    para eliminar etiquetas PHI (PatientName, PatientID, BirthDate, InstitutionName, etc.).
    """
    trace_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    with Image.open(io.BytesIO(raw_bytes)) as img:
        clean_rgb = img.convert("RGB").copy()  # descarta metadatos EXIF originales
    return clean_rgb, trace_hash


def _tf_compatible_resize(img_rgb: np.ndarray, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """
    Réplica NumPy exacta de tf.image.resize(..., method='bilinear') (half-pixel centers, sin
    antialias), para que la API ONNX reproduzca el preprocesamiento de entrenamiento/evaluación
    sin depender de TensorFlow. Devuelve float32 en rango [0, 255].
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


def _preprocess_for_arch(img_rgb: Image.Image, arch: str) -> np.ndarray:
    arr = _tf_compatible_resize(np.asarray(img_rgb.convert("RGB"), dtype=np.uint8), IMAGE_SIZE)
    arch_l = arch.lower()
    if arch_l == "densenet121":
        # Equivalente exacto a tf.keras.applications.densenet.preprocess_input (modo torch: RGB)
        arr = arr / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
    elif arch_l == "efficientnetb0":
        # EfficientNetB0 en Keras incluye capa Rescaling interna: espera [0, 255] float32
        pass
    else:
        raise ValueError(f"Arquitectura no configurada: {arch}")
    return np.expand_dims(arr, axis=0)


def _triage_priority(prob: float, threshold: float) -> str:
    if prob >= max(0.85, threshold):
        return "ALTA — Priorizar revisión radiológica inmediata"
    if prob >= threshold:
        return "MEDIA — Revisión radiológica prioritaria (sospecha)"
    return "ESTÁNDAR — Flujo regular con verificación clínica"


@app.get("/health")
def health() -> Dict:
    return {
        "status": "ok",
        "model_loaded": _STATE["session"] is not None,
        "architecture": _STATE["architecture"],
        "model_version": _STATE["model_version"],
        "clinical_threshold": _STATE["clinical_threshold"],
        "human_in_the_loop_required": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict:
    if _STATE["session"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo ONNX no cargado. Ejecuta el entrenamiento y exportación (src/export_benchmark.py) primero.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Formato no permitido: {file.content_type}. Use JPEG o PNG.")

    raw = await file.read()
    if len(raw) == 0 or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Tamaño de archivo inválido (vacío o > 15 MB).")

    try:
        clean_rgb, trace_id = _anonymize_image_bytes(raw)
        tensor = _preprocess_for_arch(clean_rgb, _STATE["architecture"])
        output = _STATE["session"].run(None, {_STATE["input_name"]: tensor})[0]
        prob = float(np.clip(output.reshape(-1)[0], 0.0, 1.0))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"No se pudo procesar la imagen: {exc}") from exc

    thr = float(_STATE["clinical_threshold"])
    pred_label = "PNEUMONIA" if prob >= thr else "NORMAL"

    return {
        "trace_id_anonimizado": trace_id,
        "probabilidad_neumonia": round(prob, 4),
        "umbral_clinico_aplicado": round(thr, 4),
        "prediccion_umbral_clinico": pred_label,
        "nivel_prioridad_triaje": _triage_priority(prob, thr),
        "version_modelo": _STATE["model_version"],
        "supervision_humana_obligatoria": True,
        "advertencia_clinica": CLINICAL_WARNING,
    }
