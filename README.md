# IAI 540 — Clasificación de Neumonía Pediátrica (`DenseNet121` vs. `EfficientNetB0` + LIME + ONNX)

Trabajo Final de Aprobación — **Carver University** | Estudiante: **Mario Pucheu**

- **Repositorio GitHub:** https://github.com/mariopp126/iai540-neumonia-pediatrica
- **Abrir en Google Colab (GPU T4):** https://colab.research.google.com/github/mariopp126/iai540-neumonia-pediatrica/blob/main/notebooks/IAI540_Neumonia_Colab.ipynb

## Estado actual: pipeline completo ejecutado con datos reales (semilla 42)

| Fase | Estado | Evidencia principal |
| :--- | :--- | :--- |
| 0. Scaffolding, EDA y partición leak-free | Completada | `outputs/metrics/eda_summary.json`, `split_summary.json`, `split_manifest.csv` |
| 1. Entrenamiento en 2 etapas (DenseNet121 y EfficientNetB0) | Completada | 4 checkpoints `.keras`, historiales CSV, `training_summary_all.json` |
| 2. Evaluación, IC 95 % bootstrap, umbrales y subgrupos | Completada | `outputs/metrics/evaluation_results.json`, `predictions_test_*.csv`, Figuras 1–6 |
| 3. Auditoría LIME (8 casos: 4 aciertos + 4 errores) | Completada | `outputs/metrics/lime_audit.json`, Figuras 7–8 |
| 4. Exportación ONNX, paridad, latencia y sostenibilidad | Completada | `outputs/models/efficientnetb0_stage2_best.onnx`, `onnx_benchmark.json`, Figuras 9–10 |
| 5. Documentación de gobernanza e informe final | Completada | `docs/model_passport.md`, `docs/ai_impact_assessment.md`, `informe/IAI540_Trabajo_Final_Mario_Pucheu.{docx,pdf}` |

### Resultados clave (conjunto test oficial intacto, n = 624)

- **Dataset:** 5.856 radiografías (Kermany et al., 2018); 0 corruptas; 32 copias exactas MD5 sin cruces entre particiones; partición oficial `val` de 16 imágenes descartada por insuficiente → nueva división ~85/15 agrupada por `patient_id` en PNEUMONIA (0 pacientes compartidos train/val): train 4.442, val 790, test 624 intacto.
- **Modelo ganador:** **EfficientNetB0 (Stage 2)** — puntuación compuesta 0,9597 (vs. DenseNet121 Stage 2).
  - Umbral estándar 0,50: ROC-AUC = **0,9721** (IC 95 % 0,9613–0,9821), PR-AUC = 0,9828, F1-macro = 0,8745, Recall = 0,9872, Especificidad = 0,7265, Brier = 0,0929.
  - Umbral clínico calibrado solo en `val` (t = **0,360**): Recall = **0,9897** (IC 95 % 0,9795–0,9974; 4 FN = 6,4 por 1.000 RX), Especificidad = 0,6880 (73 FP), F1-macro = 0,8582.
  - Subgrupos en t clínico: BACTERIA (n = 242) Recall = 0,9835 (4 FN); VIRUS (n = 148) Recall = 1,0000 (0 FN).
- **LIME (EfficientNetB0, SLIC 60 superpíxeles, 1.000 muestras, semilla 42):** 57,6 % del área positiva atribuida en banda periférica del 15 % vs. 42,4 % en zona central; aciertos 53,7 % borde vs. errores 61,5 % borde, con máximos de 91,4 % y 71,0 % en los dos falsos negativos críticos → evidencia de *shortcut learning* parcial que exige segmentación pulmonar previa / Grad-CAM.
- **ONNX (opset 17):** `max_abs_diff` Keras vs. ONNX Runtime = 3,13 × 10⁻⁵; concordancia de etiquetas 100 % (n = 120); tamaño 41,38 → 16,00 MB; latencia CPU 282,36 → **9,68 ms/img** (aceleración 29,18×); huella estimada 1,3039 → 0,0447 gCO₂eq por 1.000 RX.
- **API FastAPI (prototipo):** `/health` y `/predict` operativos con el ONNX; preprocesamiento NumPy equivalente a `tf.image.resize` (sin antialias) → concordancia de etiqueta clínica 99,36 % (620/624) frente al pipeline `tf.data` (residuo atribuible al decodificador JPEG).
- **Informe final:** `informe/IAI540_Trabajo_Final_Mario_Pucheu.pdf` — 21 páginas totales: portada (1), preliminares (1), **cuerpo principal Secciones 1–8 = 12 páginas** (pp. 3–14), referencias APA 7 (pp. 15–16), anexos A–D (pp. 17–20) y contraportada (21), con Times New Roman 11 pt y texto justificado (ver `outputs/metrics/report_audit.json`).

## Reproducción completa (local, CPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.config
python -m src.eda
python -c "from src.eda import run_eda; from src.data_pipeline import create_leak_free_split; df,_ = run_eda(); create_leak_free_split(df)"
python -m src.train
python -m src.evaluate
python -m src.explain_lime
python -m src.export_benchmark
python -m src.generate_report
```

> El dataset se descarga con `kagglehub` (`paultimothymooney/chest-xray-pneumonia`) y queda en la caché local; las rutas de las imágenes se registran en `outputs/metrics/split_manifest.csv` y `predictions_test_*.csv`.
> Los checkpoints `.keras` (~146 MB en total) se omiten de Git mediante `.gitignore`; el modelo ganador interoperable **`outputs/models/efficientnetb0_stage2_best.onnx` (16,00 MB)** sí está incluido en el repositorio para ejecutar la API FastAPI y la verificación de paridad de forma directa.
> Nota de hardware: la ejecución registrada se realizó en CPU Intel Core i5-1145G7 (8 hilos, 15,56 GB RAM, sin CUDA). El cuaderno `notebooks/IAI540_Neumonia_Colab.ipynb` clona automáticamente este repositorio y permite replicar todo el experimento en Google Colab T4.
> El informe se compila con Microsoft Word (COM) o LibreOffice para producir el PDF y auditar las páginas reales (`outputs/metrics/report_audit.json`).

## Estructura del repositorio
- `src/`: `config.py`, `eda.py`, `data_pipeline.py`, `models.py`, `train.py`, `evaluate.py`, `explain_lime.py`, `export_benchmark.py`, `generate_report.py`.
- `app/`: prototipo FastAPI (`/health`, `/predict`) y `Dockerfile`.
- `notebooks/IAI540_Neumonia_Colab.ipynb`: cuaderno reproducible para Google Colab T4.
- `docs/`: `model_passport.md` (completado con resultados reales), `ai_impact_assessment.md`, `referencias_verificadas.bib`.
- `outputs/`: figuras 300 DPI (`figures/fig01…fig10`), pesos `.keras` y ONNX (`models/`), historiales y metadatos (`logs/`), métricas, predicciones y auditorías (`metrics/`).
- `informe/`: entrega final `IAI540_Trabajo_Final_Mario_Pucheu.docx` y `.pdf`.

## Advertencia clínica
Herramienta experimental de apoyo al triaje (*Human-in-the-Loop*). No sustituye el juicio de un radiólogo calificado ni constituye diagnóstico autónomo; cualquier uso asistencial requiere validación externa prospectiva multicéntrica y operación previa en modo sombra.
