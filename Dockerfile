FROM python:3.11-slim@sha256:807598ca5fc229ee3c3df79960185d05138befcd43ebc337d0a0ac3d19612285

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    HOME=/tmp \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid 10001 --home-dir /tmp app

COPY requirements.txt requirements.lock ./
RUN python -m pip install --no-cache-dir --require-hashes \
    -r requirements.lock

COPY app.py .
COPY templates/ templates/
ARG MODEL_SHA256=3924f1cba10d913933cebacd6002607045fbfbe5b7998cb9af702e45afb59e16
ENV MODEL_SHA256=${MODEL_SHA256}
COPY best.pt .
RUN echo "${MODEL_SHA256}  /app/best.pt" | sha256sum --check --status

USER 10001:10001
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health/ready', timeout=3).close()"

CMD ["waitress-serve", "--listen=0.0.0.0:5000", "--threads=2", "app:app"]
