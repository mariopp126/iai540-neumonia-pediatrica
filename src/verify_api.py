"""Auditoría reproducible del prototipo FastAPI (/health y /predict) sobre test oficial."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.api import app
from src.config import METRICS_DIR


def run_api_verification() -> Dict:
    """
    Valida GET /health y POST /predict para las 624 imágenes reales del conjunto test oficial,
    comparando las salidas de la API ONNX contra las predicciones del pipeline tf.data.
    """
    eval_path = METRICS_DIR / "evaluation_results.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"Falta {eval_path}. Ejecuta src/evaluate.py primero.")
    eval_res = json.loads(eval_path.read_text(encoding="utf-8"))
    winner_arch = eval_res["winner"]["architecture"]
    pred_csv = METRICS_DIR / f"predictions_test_{winner_arch}_stage2.csv"
    pred_df = pd.read_csv(pred_csv)

    diffs = []
    agrees = 0
    disagree_samples = []

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200, f"/health devolvió {r_health.status_code}"
        health_payload = r_health.json()
        assert health_payload.get("model_loaded") is True, "El modelo ONNX no se cargó en /health."
        thr = float(health_payload["clinical_threshold"])

        for _, row in pred_df.iterrows():
            fp = Path(row["filepath"])
            with fp.open("rb") as fh:
                mime = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
                resp = client.post("/predict", files={"file": (fp.name, fh, mime)})
            assert resp.status_code == 200, f"/predict falló ({resp.status_code}) en {fp.name}: {resp.text}"
            body = resp.json()
            api_prob = float(body["probabilidad_neumonia"])
            csv_prob = float(row["prob_pneumonia"])
            api_pred = 1 if body["prediccion_umbral_clinico"] == "PNEUMONIA" else 0
            csv_pred = int(row["pred_clinical"])

            diff = abs(api_prob - csv_prob)
            diffs.append(diff)
            if api_pred == csv_pred:
                agrees += 1
            else:
                disagree_samples.append({
                    "filename": row["filename"],
                    "true_label": row["label_name"],
                    "csv_prob": round(csv_prob, 6),
                    "api_prob": round(api_prob, 6),
                    "abs_diff": round(diff, 6),
                    "csv_pred": csv_pred,
                    "api_pred": api_pred,
                })

    n_test = len(pred_df)
    audit = {
        "health_status": 200,
        "architecture": winner_arch,
        "model_version": health_payload.get("model_version"),
        "clinical_threshold": thr,
        "n_test": int(n_test),
        "n_agree": int(agrees),
        "n_disagree": int(n_test - agrees),
        "agreement_pct": round(100.0 * agrees / max(n_test, 1), 2),
        "mean_abs_diff": round(float(np.mean(diffs)), 6),
        "max_abs_diff": round(float(np.max(diffs)), 6),
        "disagree_samples": disagree_samples,
    }
    out_path = METRICS_DIR / "api_parity_audit.json"
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[API AUDIT] /health=200 | n={n_test} | concordancia={audit['n_agree']}/{n_test} "
        f"({audit['agreement_pct']:.2f}%) | mean|Δp|={audit['mean_abs_diff']:.4f} | "
        f"max|Δp|={audit['max_abs_diff']:.4f}"
    )
    return audit


if __name__ == "__main__":
    run_api_verification()
