# Serving image: no torch, no training code. Model files come from a mounted volume.
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install .
RUN useradd --system --uid 10001 app && mkdir -p /data/review && chown -R app /data
USER app
ENV MODELS_ROOT=/models PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["python", "-m", "defectsvc.main"]
