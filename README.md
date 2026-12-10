# PropVal Analytics — End-to-End MLOps System (Assignment 03)

Automated California Housing valuation system built across three MLOps layers:
1. **Apache Airflow (Astro CLI):** Automated retraining, champion-challenger promotion, and scheduled batch scoring.
2. **FastAPI + Gradio:** Local model serving with Pydantic v2 validation, async JSONL audit logging, hot model reloading, automated verification client, and non-root Docker containerization.
3. **AWS Free Tier:** Amazon SageMaker AI managed training and Serverless Inference, Amazon EC2 containerized FastAPI deployment, and AWS Lambda Function URL proxy.

## Prerequisites

- Python 3.11+
- Docker Desktop (WSL 2 backend on Windows) or Docker Engine on Linux
- Astronomer Astro CLI
- AWS Free Tier account

Install pinned dependencies:

```bash
pip install -r requirements.txt
```

## Step 1: Data Partitioning and Champion v1.0 Baseline

```bash
python include/ml/load_data.py --output-dir data --seed 42

python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib \
  --seed 42

python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge \
  --seed 42
```

## Step 2: Milestone 1 — Apache Airflow with Astro CLI

Initialize Astro in the repository root (if not already initialized) and start the local Airflow stack:

```bash
astro dev init
astro dev start
```

Open the Airflow UI at `http://localhost:8080`:
- Trigger `retrain_and_promote_pipeline` (`@daily`) to merge `baseline_train.csv` + `new_batch.csv`, train `RandomForestRegressor` and `HistGradientBoostingRegressor` in parallel, evaluate on `eval_holdout.csv`, and promote the winning challenger to `artifacts/champion/` (archiving v1.0.0 to `artifacts/archive/v1.0.0/`).
- Trigger `batch_scoring_pipeline` (`0 */6 * * *`) to score `data/incoming_scoring.csv`, write `artifacts/predictions/batch_<run_id>.csv`, and update `artifacts/batch_stats.json`.

## Step 3: Milestone 2 — Local FastAPI Serving, Frontend, Client, and Docker

Start the FastAPI backend:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

In a second terminal, start the Gradio frontend card:

```bash
python frontend/app.py
```

Open the frontend at `http://127.0.0.1:7860`.

In a third terminal, run the automated verification client:

```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

Build and run the lean non-root Docker container locally:

```bash
docker build -t propval-api:1.0.0 .
docker run --rm -p 8000:8000 propval-api:1.0.0
```

Verify the containerized API:

```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

## Step 4: Milestone 3 — AWS Free Tier Deployment

1. **Amazon SageMaker AI:** Upload `data/baseline_train.csv`, `data/new_batch.csv`, `data/eval_holdout.csv`, and `aws/sagemaker_train.py` to your SageMaker Studio / Notebook instance (`ml.t3.medium`), train to produce `model.tar.gz` in the default S3 bucket, and deploy a SageMaker Serverless Inference Endpoint (1024 MB or 2048 MB memory, max concurrency 2).
2. **Amazon EC2:** Launch an Ubuntu 24.04 LTS `t3.micro` instance with inbound TCP 22 (your IP) and TCP 8000, install Docker, clone the repository, build the image, and run:

```bash
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-california-housing-serverless \
  -e AWS_REGION=us-east-1 \
  propval-api:1.0.0
```

Verify remotely from your laptop:

```bash
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

3. **AWS Lambda Proxy:** Create a Python 3.12/3.13 Lambda function using `aws/lambda_function.py`, set environment variable `EC2_API_URL=http://<EC2_PUBLIC_IP>:8000`, enable a Function URL (auth type `NONE`), and test with `curl`.
4. **Mandatory Teardown:** Delete the SageMaker Serverless Endpoint, disable/delete the Lambda Function URL, and stop/terminate the EC2 instance after capturing all screenshots.
