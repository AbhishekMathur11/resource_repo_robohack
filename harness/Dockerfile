# BluPe-compatible /act server. Build from the harness folder:
#   docker build -t act-server harness
#   docker run -p 8000:8000 -e ACT_API_KEY=... act-server
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]" && useradd --create-home app
USER app
EXPOSE 8000
CMD ["ea", "serve", "--backend", "hold", "--host", "0.0.0.0", "--port", "8000"]
