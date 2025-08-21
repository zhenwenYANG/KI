# Base: Linux (Debian slim)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_NO_CACHE_DIR=on \
    STORAGE_DIR=/data/storage \
    UPLOADS_DIR=/data/uploads

# System deps (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /app

# Copy backend code and requirements
COPY backend/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Copy application source
COPY backend/ /app/

# Prepare data dirs
RUN mkdir -p ${STORAGE_DIR} ${UPLOADS_DIR}

EXPOSE 1010

# Run with uvicorn on port 1010 (Linux)
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "1010"]
