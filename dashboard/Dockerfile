# Container image for the dashboard alone (no cluster): serves the Parquet
# snapshots in dashboard/data/. Build from the repository root:
#   docker build -f dashboard/Dockerfile -t cricket-dashboard .
#   docker run --rm -p 8501:8501 cricket-dashboard
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DASHBOARD_DATA_SOURCE=parquet

WORKDIR /app
COPY dashboard/requirements.txt dashboard/requirements.txt
RUN pip install -r dashboard/requirements.txt

COPY .streamlit/config.toml .streamlit/config.toml
COPY dashboard/ dashboard/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# Hosts such as Render set PORT; default to Streamlit's own.
CMD ["sh", "-c", "streamlit run dashboard/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
