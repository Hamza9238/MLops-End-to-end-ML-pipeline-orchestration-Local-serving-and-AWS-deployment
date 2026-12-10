FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser

RUN pip install --no-cache-dir \
    numpy==2.2.3 \
    pandas==2.2.3 \
    scikit-learn==1.6.1 \
    joblib==1.5.3 \
    fastapi==0.135.1 \
    uvicorn==0.41.0 \
    pydantic==2.11.7 \
    python-dotenv==1.2.2 \
    boto3==1.37.38

COPY --chown=appuser:appgroup app/ ./app/
COPY --chown=appuser:appgroup artifacts/champion/ ./artifacts/champion/

RUN mkdir -p /app/artifacts && chown -R appuser:appgroup /app/artifacts

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
