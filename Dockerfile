FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    MODEL_BACKEND=ort_int8 \
    MODEL_DIR=artifacts/pt_model \
    ONNX_FP32_PATH=artifacts/onnx/model_fp32.onnx \
    ONNX_INT8_PATH=artifacts/onnx/model_int8.onnx \
    ENABLE_BATCHING=true \
    MAX_BATCH_SIZE=16 \
    MAX_WAIT_MS=10 \
    INTRA_OP_THREADS=2

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
