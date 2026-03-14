FROM python:3.11-slim AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --upgrade pip && pip install --prefix=/install --no-cache-dir -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/ ./app/
COPY pretrained_models/ ./pretrained_models/
COPY run.py .

RUN mkdir -p /app/model_cache

ENV TF_CPP_MIN_LOG_LEVEL=3
ENV FLASK_DEBUG=false
ENV PORT=5000

EXPOSE 5000
CMD ["gunicorn","--bind","0.0.0.0:5000","--workers","1","--threads","2","--timeout","120","--keep-alive","5","--log-level","info","run:app"]
