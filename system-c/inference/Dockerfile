# Match the ML member's Python version before building a real-model image.
FROM python:3.13.3-slim
WORKDIR /app
COPY requirements-runtime.txt requirements-model.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt -r requirements-model.txt
COPY app.py benchmark.py start.sh ./
RUN chmod +x start.sh
ENTRYPOINT ["/app/start.sh"]
