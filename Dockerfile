FROM python:3.11-slim

WORKDIR /app

ENV BIACO_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
ENV BIACO_EMBED_BATCH_SIZE=24

# Dependencias del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-descargar el modelo para que el startup sea mas rapido
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['BIACO_EMBEDDING_MODEL'])"

# Copiar codigo de la app
COPY main.py .
COPY templates/ templates/

# Crear directorio temporal para archivos Excel
RUN mkdir -p /tmp/biaco_exports

EXPOSE 7860

# Gunicorn con timeout largo porque la carga inicial del modelo toma tiempo
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--timeout", "300", "--workers", "1", "--threads", "2", "main:app"]
