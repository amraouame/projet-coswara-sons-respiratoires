# Image de déploiement de la démo (CPU).
# docker build -t coswara-demo .
# docker run -p 7860:7860 coswara-demo
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/ scripts/
COPY app/ app/
COPY models/demo.joblib models/demo.joblib
EXPOSE 7860
CMD ["python", "app/app.py", "--bundle", "models/demo.joblib"]
