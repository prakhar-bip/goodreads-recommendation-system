FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=2
ENV HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install lightweight serving dependencies only (no PyTorch/TensorFlow bloat)
COPY requirements-deploy.txt /app/
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy serving source code and compact pre-trained artifacts
COPY src/__init__.py /app/src/__init__.py
COPY src/api /app/src/api
COPY artifacts /app/artifacts

# Pre-cache ONNX MiniLM weights during image build for instant cold starts
RUN python -c "from src.api.semantic import ONNXMiniLMEncoder; ONNXMiniLMEncoder()"

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
