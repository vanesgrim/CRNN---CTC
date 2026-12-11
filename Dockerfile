FROM python:3.12.16-slim-bookworm
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    torch==2.15.0 opencv-python==5.1.0.95 numpy==2.5.5 requests==2.34.2 matplotlib==3.11.2

COPY src/ src/
COPY scripts/benchmark_cache.py scripts/
ENTRYPOINT ["python", "-B", "scripts/benchmark_cache.py", "--policies", "lfu", "--scenarios", "frecuente", "--capacities", "32", "--images", "100", "--requests", "1000", "--repeats", "5", "--warmup", "10", "--seed", "42", "--threads", "1"]
