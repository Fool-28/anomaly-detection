FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY anomaly anomaly
COPY pipeline pipeline
COPY dashboard dashboard
COPY models models
ENV PYTHONUNBUFFERED=1
