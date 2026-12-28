"""Configuración centralizada, rutas, semillas y metadatos del proyecto IAI 540."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List

# Rutas principales (relativas a proyecto_iai540_neumonia/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
COURSE_ROOT = PROJECT_ROOT.parent

DATA_DIR = Path(os.getenv("IAI540_DATA_DIR", str(PROJECT_ROOT / "data")))
DATASET_DIR = Path(os.getenv("IAI540_DATASET_DIR", str(DATA_DIR / "chest_xray")))
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
DOCS_DIR = PROJECT_ROOT / "docs"
REPORT_DIR = PROJECT_ROOT / "informe"
TEMPLATE_DOCX = COURSE_ROOT / "Plantilla - Trabajo final.docx"

# Asegurar existencia de carpetas de salida
for _d in (FIGURES_DIR, MODELS_DIR, LOGS_DIR, METRICS_DIR, DOCS_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ProjectConfig:
    # Metadatos académicos configurables
    estudiante: str = "Mario Pucheu"
    id_estudiante: str = "[OPCIONAL: completar o eliminar línea]"
    docente: str = "[OPCIONAL: completar nombre del docente]"
    fecha_entrega: str = "28 de diciembre de 2026"
    repo_url: str = "https://github.com/mariopp126/iai540-neumonia-pediatrica"
    asignatura: str = "Deep Learning Applied to Complex Problem Solving (IAI 540)"
    institucion: str = "Carver University"
    organizacion_contexto: str = (
        "Hospital Materno-Infantil Metropolitano (escenario verosímil ilustrativo "
        "en Santo Domingo, República Dominicana)"
    )

    # Reproducibilidad
    seed: int = 42

    # Datos e imagen
    image_size: tuple[int, int] = (224, 224)
    channels: int = 3
    class_names: tuple[str, str] = ("NORMAL", "PNEUMONIA")
    val_ratio: float = 0.15  # ~85% train / ~15% val tras fusionar train+val oficiales

    # Entrenamiento (valores por defecto orientados a GPU T4; en CPU se ajusta)
    batch_size_gpu: int = 32
    batch_size_cpu: int = 16
    stage1_epochs: int = 15
    stage2_epochs: int = 15
    stage1_lr: float = 1e-3
    stage2_lr: float = 1e-5
    fine_tune_unfreeze_ratio: float = 0.28  # ~25-30% superior no-BatchNorm
    dropout_head_1: float = 0.4
    dropout_head_2: float = 0.3
    dense_units: int = 128
    early_stopping_patience_s1: int = 5
    early_stopping_patience_s2: int = 5
    reduce_lr_patience: int = 2
    monitor_metric: str = "val_auc"

    # Evaluación estadística
    bootstrap_iterations: int = 1000
    clinical_target_sensitivity: float = 0.96

    # LIME
    lime_num_samples: int = 1000
    lime_num_features: int = 8
    lime_top_labels: int = 1

    # Sostenibilidad (supuestos explícitos documentados para estimación si no hay codecarbon)
    cpu_tdp_watts_assumed: float = 28.0       # Intel Core i5-1145G7 TDP configurable típico
    gpu_t4_tdp_watts_assumed: float = 70.0     # NVIDIA T4 TDP nominal
    pue_assumed: float = 1.25                  # Power Usage Effectiveness de referencia
    grid_co2_g_per_kwh_assumed: float = 475.0  # Promedio global de referencia (IEA)

    # Identificador de arquitectura
    architectures: tuple[str, str] = ("densenet121", "efficientnetb0")

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


CFG = ProjectConfig()


def set_global_seed(seed: int = CFG.seed) -> None:
    """Fija semillas para Python, NumPy y TensorFlow para máxima reproducibilidad."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def detect_hardware_and_env() -> Dict:
    """Recopila metadatos reales del entorno hardware/software y los guarda en JSON."""
    import importlib.metadata as md
    import sys

    pkgs_to_check: List[str] = [
        "tensorflow", "keras", "numpy", "pandas", "scipy",
        "scikit-learn", "scikit-image", "pillow", "opencv-python-headless",
        "matplotlib", "seaborn", "lime", "tf2onnx", "onnx", "onnxruntime",
        "python-docx", "pypdf", "pymupdf", "fastapi", "uvicorn", "codecarbon",
    ]
    installed = {
        d.metadata["Name"].lower(): d.version
        for d in md.distributions()
        if d.metadata.get("Name")
    }
    pkg_versions = {p: installed.get(p.lower()) for p in pkgs_to_check}

    gpu_info: Dict = {"cuda_available": False, "devices": []}
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        gpu_info["devices"] = [g.name for g in gpus]
        gpu_info["cuda_available"] = len(gpus) > 0
    except Exception as exc:
        gpu_info["error"] = str(exc)

    ram_total_gb = None
    ram_free_gb = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_free_gb = round(vm.available / (1024 ** 3), 2)
    except ImportError:
        pass

    meta = {
        "generated_at": datetime.now().isoformat(),
        "seed": CFG.seed,
        "config_hash": CFG.config_hash(),
        "config": asdict(CFG),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "processor": platform.processor(),
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "gpu": gpu_info,
        "packages": pkg_versions,
        "dataset_exists": DATASET_DIR.exists(),
    }

    out_path = LOGS_DIR / "run_metadata.json"
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def verify_dataset_layout(dataset_dir: Path | None = None) -> Dict:
    """Verifica que train/val/test con NORMAL y PNEUMONIA existan y reporta conteos reales."""
    dataset_dir = Path(dataset_dir or os.getenv("IAI540_DATASET_DIR", str(DATASET_DIR)))
    expected_splits = ("train", "val", "test")
    expected_classes = CFG.class_names
    result: Dict = {"dataset_dir": str(dataset_dir), "valid": False, "counts": {}, "missing": []}

    if not dataset_dir.exists():
        result["missing"].append(str(dataset_dir))
        return result

    exts = {".jpeg", ".jpg", ".png", ".bmp"}
    for sp in expected_splits:
        result["counts"][sp] = {}
        for cls in expected_classes:
            cls_dir = dataset_dir / sp / cls
            if not cls_dir.exists():
                result["missing"].append(str(cls_dir))
                result["counts"][sp][cls] = 0
            else:
                files = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
                result["counts"][sp][cls] = len(files)

    result["valid"] = len(result["missing"]) == 0 and all(
        result["counts"][sp][cls] > 0
        for sp in expected_splits
        for cls in expected_classes
    )
    return result


if __name__ == "__main__":
    info = detect_hardware_and_env()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("\nVerificación de dataset:")
    print(json.dumps(verify_dataset_layout(), indent=2, ensure_ascii=False))
