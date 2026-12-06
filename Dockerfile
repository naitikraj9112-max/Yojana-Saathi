FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY web ./web

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps .

ENV PYTHONPATH=/app/src
ENV YOJANA_DB_PATH=/tmp/yojana_saathi.db
ENV YOJANA_SCHEMES_PATH=/app/data/schemes.json

EXPOSE 8000

CMD ["sh", "-c", "python -m yojana_saathi serve --host 0.0.0.0 --port ${PORT:-8000}"]
