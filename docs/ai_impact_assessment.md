# Síntesis de Evaluación de Impacto de IA (AI Impact Assessment)

Inspirado en la plantilla co-diseñada por Bogucka et al. (2024) y alineado con ISO/IEC 42001:2023, EU AI Act (sistemas de alto riesgo), NIST AI RMF y PDPC (2020). Contexto organizacional: escenario verosímil ilustrativo (Hospital Materno-Infantil Metropolitano, Santo Domingo, República Dominicana). Cualquier parámetro operativo se rotula como supuesto ilustrativo de referencia.

## 1. Clasificación de Riesgo
- EU AI Act: Sistema de Alto Riesgo (Anexo III — apoyo a decisiones en diagnóstico/triaje de salud).
- Impacto clínico principal: Asimetría de costos entre Falsos Negativos (retraso en tratamiento de neumonía pediátrica → riesgo grave) y Falsos Positivos (revisión adicional / sobre-derivación temporal → sobrecarga moderada).
- Evidencia empírica del modelo ganador (EfficientNetB0 Stage 2): con umbral clínico t = 0,360 calibrado solo en validación, en test se observaron 4 FN (6,4 por 1.000 RX) y 73 FP (117,0 por 1.000 RX), con sensibilidad = 0,9897 y especificidad = 0,6880; el umbral estándar 0,50 produjo 5 FN y 64 FP. El subgrupo BACTERIA concentró 4 de los 4 FN en t clínico (sensibilidad = 0,9835; VIRUS = 1,0000), señalando dónde focalizar la auditoría clínica.

## 2. Derechos, Principios Bioéticos y Mitigaciones
- Beneficencia: Riesgo = tiempos prolongados de espera en urgencias pediátricas. Mitigación = priorización de lectura radiológica mediante cola de triaje (latencia ONNX CPU = 9,68 ms/img; 100 % de concordancia con Keras).
- No Maleficencia: Riesgo = falsos negativos no detectados. Mitigación = calibración de umbral clínico en val buscando sensibilidad ≥ 0,96 (alcanzada: 0,9897 en test) + revisión médica obligatoria.
- Autonomía: Riesgo = sesgo de automatización (automation bias). Mitigación = flujo Human-in-the-Loop, advertencia explícita en la API, prohibición de diagnóstico autónomo.
- Justicia y Equidad: Riesgo = domain shift desde cohorte pediátrica unicéntrica (China) a población dominicana; duplicados casi-estructurales (1.212 por dHash) y diferencias de relación de aspecto entre clases (mediana 1,416 global). Mitigación = validación local externa, auditoría por subgrupo (BACTERIA vs. VIRUS) y monitoreo de data drift.
- Explicabilidad: Riesgo = opacidad de CNN profundas y atajos (shortcut learning). Mitigación = auditoría local con LIME (8 casos: 4 aciertos, 4 errores): 42,4 % del área positiva en zona central y 57,6 % en banda periférica del 15 %; 53,7 % borde en aciertos frente a 61,5 % en errores, con máximos de 91,4 % (FN bacteriano person173) y 71,0 % (FN person108), donde la evidencia se concentra en hombros, cuello y bordes. Se requiere segmentación pulmonar previa, Grad-CAM y revisión ciega por radiólogos.

## 3. Privacidad y Gobernanza de Datos
- Desidentificación: Eliminación de metadatos EXIF/DICOM PHI antes de inferencia; trazabilidad mediante hash SHA-256 truncado.
- Arquitectura Edge/Local: Inferencia mediante ONNX Runtime local (modelo de 16,00 MB, paridad numérica max_abs_diff = 3,13 × 10⁻⁵) para minimizar transferencia de imágenes clínicas hacia la nube.
- Cumplimiento regional: Considerar normativa nacional de protección de datos y brechas de madurez señaladas por CEPAL (ILIA 2025).
- Sostenibilidad: huella estimada de inferencia por 1.000 RX en CPU: 0,0447 gCO₂eq con ONNX frente a 1,3039 gCO₂eq con Keras nativo; entrenamiento completo del ganador: 0,008882 kWh y 4,22 gCO₂eq estimados (supuestos TDP = 28 W, PUE = 1,25, red = 475 gCO₂/kWh).

## 4. Riesgos Operativos y Plan de Monitoreo (MLOps)
- Despliegue por fases: (1) validación retrospectiva local → (2) shadow mode prospectivo → (3) piloto supervisado en triaje.
- Disparadores de pausa (kill-switch): caída de sensibilidad bajo el umbral aprobado, drift de distribución de intensidades/equipos RX o aumento anómalo de discordancias entre radiólogos y el modelo.
- Métricas de vigilancia continua: sensibilidad global y por subgrupo etiológico, tasa de FN por 1.000 RX, especificidad, Brier Score, calibración (curva de fiabilidad) y proporción de atribuciones LIME en banda periférica.
