# Contenedor ligero de referencia para inferencia ONNX (CPU) en microservicios hospitalarios
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias mínimas de inferencia (sin TensorFlow completo)
RUN pip install --no-cache-dir \
    fastapi>=0.110.0 \
    uvicorn>=0.29.0 \
    python-multipart>=0.0.9 \
    onnxruntime>=1.17.0 \
    pillow>=10.0.0 \
    numpy>=1.26.0

# Crear usuario no privilegiado (buena práctica de seguridad)
RUN useradd -m -u 1001 appuser

COPY app/api.py /app/app/api.py
# Copiar artefactos reales generados tras el entrenamiento/exportación:
# COPY outputs/models/*.onnx /app/outputs/models/
# COPY outputs/metrics/onnx_benchmark.json /app/outputs/metrics/onnx_benchmark.json

RUN mkdir -p /app/outputs/models /app/outputs/metrics && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
