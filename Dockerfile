FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock LICENSE ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
COPY api ./api
COPY artifacts/demo ./artifacts/demo
COPY results/drift_monitoring_windows.csv ./results/
RUN uv sync --frozen --no-default-groups

RUN useradd --create-home app && mkdir -p /app/data/processed && chown -R app /app/data
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
