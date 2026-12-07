FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cellgemma_core.py server.py ./
COPY data/ ./data/

ENV CELLGEMMA_LOAD_MODE=bf16
ENV CELLGEMMA_API_ONLY=1
ENV CELLGEMMA_PRELOAD=1
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
