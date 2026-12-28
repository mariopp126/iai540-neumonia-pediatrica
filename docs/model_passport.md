# Pasaporte de Modelo de IA (Model Passport — Salud)

Inspirado en el marco AI Model Passport de Kalokyri et al. (2025) para trazabilidad de datos y sistemas de IA transparentes en salud. Estado: v1.0 — completado con artefactos reales de la ejecución del pipeline (semilla 42). Todos los valores provienen de outputs/metrics/, outputs/logs/ y outputs/models/.

## 1. Identificación General
- Nombre del sistema: Clasificador Binario de Neumonía Pediátrica en Radiografía de Tórax (IAI 540).
- Autor / Responsable: Mario Pucheu (Carver University).
- Versión: v1.0-prototype.
- Arquitecturas evaluadas: DenseNet121 vs. EfficientNetB0 (Transfer Learning + Fine-Tuning en 2 etapas).
- Modelo ganador seleccionado: EfficientNetB0 (Stage 2, checkpoint outputs/models/efficientnetb0_stage2_best.keras; puntuación compuesta = 0,9597; 4.218.788 parámetros totales).
- Formato interoperable: ONNX (opset=17, exportación tf2onnx vía from_keras; outputs/models/efficientnetb0_stage2_best.onnx, 16,00 MB).
- Hash de configuración / semilla: 4b26dba844b9 (semilla 42, registrado en outputs/logs/run_metadata.json).

## 2. Uso Previsto y Fuera de Alcance
- Uso previsto: Apoyo a la priorización de lectura (triaje) de radiografías anteroposteriores pediátricas de tórax (NORMAL vs. PNEUMONIA) bajo supervisión humana obligatoria (Human-in-the-Loop).
- Fuera de alcance: Diagnóstico autónomo, pacientes adultos (> 5 años), radiografías portátiles con calidad degradada no validada, proyección lateral, clasificación etiológica definitiva (bacteriana vs. viral) para prescripción antibiótica.

## 3. Trazabilidad de Datos
- Origen: Kermany et al. (2018), Chest X-Ray Images (Pneumonia) — Guangzhou Women and Children's Medical Center (pacientes pediátricos de 1 a 5 años); 5.856 imágenes en total.
- Auditoría de calidad y duplicados: 0 imágenes corruptas y 0 arreglos con valores nulos; 5.573 archivos en escala de grises (modo L) y 283 en RGB; resoluciones heterogéneas (ancho 384–2.916 px, mediana 1.281; alto 127–2.713 px, mediana 888; relación de aspecto 0,835–3,379, mediana 1,416). Se detectaron 32 copias exactas duplicadas por MD5 en 30 grupos, con 0 duplicados cruzados entre particiones o etiquetas (solapamiento MD5 train/val = 0, train/test = 0, val/test = 0). El hash perceptual dHash (64 bits) señaló 1.212 posibles casi-duplicados estructurales. La partición oficial de validación (16 imágenes: 8 NORMAL / 8 PNEUMONIA, 0 VIRUS) se consideró estadísticamente insuficiente.
- Partición aplicada: Re-partición ~85/15 agrupada por patient_id en PNEUMONIA (1.395 pacientes únicos en train y 247 en val; solapamiento train/val = 0) y estratificada en NORMAL; test/ oficial (624 imágenes: 234 NORMAL / 390 PNEUMONIA; 242 BACTERIA / 148 VIRUS) mantenido intacto. Conteos finales: train 4.442 (1.146 NORMAL / 3.296 PNEUMONIA), val 790 (203 NORMAL / 587 PNEUMONIA). Pesos de clase balanceados calculados solo en train: NORMAL = 1,938045; PNEUMONIA = 0,673847.
- Limitaciones poblacionales: Cohorte unicéntrica; riesgo de domain shift ante otros equipos de rayos X, parámetros de exposición y poblaciones latinoamericanas.

## 4. Desempeño y Umbrales Clínicos
- ROC-AUC / PR-AUC / F1-macro (test, umbral 0.50, IC 95 % bootstrap = 1.000 remuestreos): ROC-AUC = 0,9721 (IC 95 %: 0,9613–0,9821); PR-AUC = 0,9828; F1-macro = 0,8745 (IC 95 %: 0,8459–0,9005); Brier = 0,0929; Log-Loss = 0,3974; Exactitud = 0,8894.
- Sensibilidad / Especificidad con umbral estándar (0.50): Sensibilidad (Recall) = 0,9872 (IC 95 %: 0,9744–0,9974; 5 FN, 385 TP); Especificidad = 0,7265 (IC 95 %: 0,6667–0,7778; 64 FP, 170 TN); Precisión PNEUMONIA = 0,8575.
- Umbral clínico calibrado exclusivamente en val: t = 0.360 (tamizaje orientado a sensibilidad ≥ 0,96 en validación). En test: Sensibilidad = 0,9897 (IC 95 %: 0,9795–0,9974; 4 FN, 386 TP; 6,4 FN por 1.000 RX); Especificidad = 0,6880 (IC 95 %: 0,6325–0,7436; 73 FP, 161 TN); F1-macro = 0,8582; Exactitud = 0,8766.
- Error por subgrupo (BACTERIA vs. VIRUS): BACTERIA (n = 242): sensibilidad = 0,9835 en t = 0,50 (4 FN) y 0,9835 en t clínico (4 FN); VIRUS (n = 148): sensibilidad = 0,9932 en t = 0,50 (1 FN) y 1,0000 en t clínico (0 FN).
- Comparador (DenseNet121, Stage 2, t = 0.50): ROC-AUC = 0,9692 (IC 95 %: 0,9559–0,9808); PR-AUC = 0,9795; F1-macro = 0,8649; Brier = 0,0908; Sensibilidad = 0,9846; Especificidad = 0,7094. En su umbral clínico (0,390): Sensibilidad = 0,9897; Especificidad = 0,6838; F1-macro = 0,8561.

## 5. Interpretabilidad y Auditoría de Artefactos
- Método XAI: LIME (SLIC, 60 superpíxeles, num_samples=1000, top-8 superpíxeles, random_seed=42) sobre el modelo ganador EfficientNetB0 Stage 2; 4 aciertos (TP BACTERIA, TP VIRUS, 2 TN) y 4 errores (2 FN críticos, 2 FP) documentados en outputs/metrics/lime_audit.json y Figuras 7–8.
- Auditoría de atajos (shortcut learning): Promedio del área positiva atribuida por LIME en la banda periférica (15 % marginal) = 57,6 % frente a 42,4 % en zona central. En aciertos: 53,7 % borde / 46,3 % centro; en errores: 61,5 % borde / 38,5 % centro. Rango por caso: 35,7 % (FP IM-0022-0001.jpeg) a 91,4 % (FN bacteriano person173_bacteria_831.jpeg, con solo 8,6 % en zona central); el otro FN crítico (person108_bacteria_511.jpeg) concentra 71,0 % en banda periférica. La atribución predominante en márgenes (hombros, cuello, pared lateral, marcadores "R") confirma vulnerabilidad relevante a atajos, coherente con las diferencias de relación de aspecto del dataset.

## 6. Interoperabilidad, Latencia y Sostenibilidad
- Paridad numérica Keras vs. ONNX (max_abs_diff): 3,13 × 10⁻⁵ (media 2,01 × 10⁻⁶; concordancia de etiquetas con umbral clínico = 100,0 % sobre n = 120 radiografías de test).
- Latencia media / p95 en CPU (ms/img, lote = 1, 50 iteraciones tras 5 de calentamiento): Keras nativo 282,36 / 309,67 ms; ONNX Runtime CPU 9,68 / 13,62 ms (aceleración = 29,18×). Tamaño: 41,38 MB (.keras) → 16,00 MB (.onnx).
- Energía y CO₂eq estimados: por cada 1.000 inferencias en CPU: Keras 0,002745 kWh / 1,3039 gCO₂eq; ONNX 0,000094 kWh / 0,0447 gCO₂eq (supuestos: TDP CPU = 28 W, PUE = 1,25, red = 475 gCO₂/kWh; estimación analítica, no medición directa). Entrenamiento completo del ganador: 913,53 s (15,2 min), 0,008882 kWh, 4,22 gCO₂eq estimados.
- Nota metodológica: la latencia Keras nativo corresponde a la invocación directa en modo eager por imagen (ruta de una petición unitaria); ONNX Runtime aplica optimizaciones de grafo, por lo que la aceleración refleja la mejora práctica de despliegue, no una comparación de precisión numérica.
- Paridad de preprocesamiento en la API: el redimensionado bilineal de la API replica tf.image.resize (half-pixel centers, sin antialias) mediante NumPy; sobre los 624 casos de test la concordancia de etiqueta clínica con el pipeline tf.data es 99,36 % (diferencias residuales atribuibles únicamente al decodificador JPEG, ±1–3 niveles).

## 7. Condiciones para Paso a Producción
1. Validación clínica externa prospectiva multicéntrica en la población objetivo.
2. Operación previa en shadow mode (modo sombra) sin impactar decisiones clínicas.
3. Revisión por comité de ética, bioseguridad y oficial de protección de datos.
4. Plan activo de monitoreo de data drift y reevaluación periódica de FN/FP.
