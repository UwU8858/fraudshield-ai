FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Only what the API needs (no matplotlib, streamlit or test tools).
COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY api.py .
COPY src/ ./src/
COPY models/ ./models/

# Run as an unprivileged user; the only thing it writes is the prediction log.
RUN useradd --system --no-create-home --uid 10001 fraudshield \
    && mkdir -p logs \
    && chown fraudshield logs
USER fraudshield

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
