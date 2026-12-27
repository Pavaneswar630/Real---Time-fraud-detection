# High-Performance Real-Time Fraud Detection Microservice

## Overview

This project is a production-oriented backend service for real-time transaction fraud scoring. It combines Django REST Framework, Gunicorn with cooperative `gevent` workers, Redis as a rolling feature store, PostgreSQL as an audit ledger, and TensorFlow for neural-network inference.

The serving path is designed to keep request work bounded and observable:

1. Validate the transaction payload.
2. Read the user's recent aggregate features from Redis.
3. Evaluate the preloaded fraud model.
4. Return an approval, flag, rejection, or manual-review decision.
5. Dispatch the audit record to a background PostgreSQL writer without waiting for the database round trip.

The repository also includes a Kafka and PySpark streaming ingestion path. Spark maintains rolling transaction aggregates and writes monotonic feature snapshots to Redis for low-latency serving.

## Problem Statement And Concurrency Challenge

Earlier benchmark figures were not collected with a fixed payload and identical before/after conditions, so they are not reported as comparable performance results here. Use the fixed benchmark below to produce new measurements.

The bottleneck was not a single slow dependency. Several costs compounded under concurrency:

- TensorFlow execution was reached through a model wrapper and could incur first-call graph work on a request thread.
- Dynamic TensorFlow invocation made retracing and wrapper overhead possible.
- TensorFlow's default native thread pools multiplied the number of runnable threads across Gunicorn workers.
- A synchronous native C++ inference call could hold a `gevent` worker's execution path and starve other greenlets.
- A request could wait on database persistence even though the audit record was not needed to produce the scoring decision.
- A client-side benchmark with too many Python threads could measure load-generator contention instead of service latency.

The refactor separates one-time model preparation from request-time inference, constrains CPU parallelism, isolates blocking native execution, and makes the benchmark capable of both safe local tests and controlled burst tests.

## System Architecture

```mermaid
flowchart LR
    K[Kafka raw-transactions] --> S[PySpark Structured Streaming]
    S -->|rolling HSET features| R[(Redis feature store)]

    C[Client / hey / wrk / benchmark_load.py] --> G[Gunicorn gevent workers]
    G --> V[Django scoring endpoint]
    V -->|pooled HGETALL| R
    V -->|scaled V1..V28 + Amount| T[Warm TensorFlow infer_fn]
    T --> V
    V -->|background dispatch| Q[gevent ThreadPool]
    Q --> P[(PostgreSQL audit ledger)]
    V --> M[Prometheus metrics and JSON timing logs]
```

### Ingress

The Django service is run by Gunicorn with four cooperative `gevent` workers and up to 1,000 worker connections per process. The container entrypoint is:

```bash
gunicorn fraud_service.wsgi:application \
  --bind 0.0.0.0:8000 \
  --worker-class gevent \
  --workers 4 \
  --worker-connections 1000 \
  --timeout 60
```

### State And Caching

Redis stores rolling per-user features such as transaction velocity, recent aggregate amount, and the timestamp of the latest update. Each Django worker uses its own Redis connection pool with `max_connections=300`, one-second socket and connect timeouts, and a stateful circuit breaker. When Redis is unavailable or features are too stale, the endpoint routes the transaction to `MANUAL_REVIEW` instead of silently approving it.

### Inference Engine

Each Django worker loads the Keras model and fitted scaler once in `ScoringConfig.ready()`. The model is called through a concrete TensorFlow function with a fixed 29-feature input signature:

```python
@tf.function(
    input_signature=[
        tf.TensorSpec(shape=[None, 29], dtype=tf.float32)
    ]
)
def infer_fn(input_tensor):
    return self.model(input_tensor, training=False)
```

The function is warmed before the worker accepts traffic. The request requires `V1` through `V28` plus `amount`; serving maps the latter to the dataset's `Amount` column, applies the persisted scaler in the exact order `[V1..V28, Amount]`, and invokes the compiled function. Redis aggregates continue to drive staleness/routing, not the model features.

### Persistence

Audit writes are submitted to an isolated background executor. The request thread records the dispatch duration and returns the scoring response without waiting for `ScoredTransaction.objects.create()` to complete. A unique `transaction_id` constraint prevents duplicate ledger rows when concurrent retries enqueue the same transaction.

## Engineering Deep-Dive: Root Cause Analysis And Solutions

### Eliminating Wrapper Overhead And Retracing

The serving path loads the trained Keras model and scaler once, creates a strict `@tf.function` with an input shape of `[None, 29]`, and performs a boot-time warm-up call. Missing or incompatible artifacts stop startup; there is no heuristic fallback.

The request path obtains the Django app configuration and calls `infer_fn` directly:

```python
app_config = django_apps.get_app_config("scoring")
feature_values = [data[f"V{i}"] for i in range(1, 29)] + [data["amount"]]
scaled = app_config.model.scaler.transform([feature_values])
prediction = app_config.infer_fn(tf.convert_to_tensor(scaled, dtype=tf.float32))
probability = float(prediction[0][0].numpy())
```

The production Docker image installs `tensorflow-cpu==2.15.0`. The application refuses to start if either trained artifact is missing or does not match the feature schema.

### CPU Core Thrashing Prevention

Four Gunicorn workers can otherwise each create TensorFlow native worker pools, multiplying runnable threads beyond the available CPU cores. During startup, the service constrains TensorFlow's internal pools:

```python
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
```

This keeps the per-request CPU footprint predictable and prevents oversubscription from turning concurrent inference into scheduler contention.

### Event-Loop Starvation Resolution

`gevent` cooperatively schedules greenlets, but a synchronous native C++ TensorFlow call does not necessarily yield to the event loop. The service therefore dispatches TensorFlow inference to a dedicated `gevent.threadpool.ThreadPool` with four OS-backed threads:

```python
_tf_inference_pool = ThreadPool(4)
probability = _tf_inference_pool.spawn(_run_tensor_inference).get()
```

The inference still completes before the response is returned, but the native call is isolated from the worker's cooperative scheduling path. Redis I/O and other greenlets remain responsive while CPU inference is running.

### Asynchronous Audit Dispatch

PostgreSQL is an audit dependency, not a prerequisite for calculating the fraud decision. The request path builds the audit payload and submits it to an eight-worker background executor. Database connection cleanup occurs inside the worker so connections are not leaked across thread boundaries. Database failures are logged and reported to the PostgreSQL circuit breaker without delaying the client response.

## Model Training & Evaluation

The trainer uses Kaggle's Credit Card Fraud Detection data (284,807 transactions) and exactly the same ordered input columns as serving: `V1` through `V28`, then `Amount`. It drops `Time`, uses a stratified 70/15/15 split, fits the scaler on the training split only, and saves both artifacts under `models/`.

Download the dataset using Kaggle CLI credentials configured locally (do not commit credentials or the CSV):

```powershell
python -m pip install -r requirements.txt
python -m pip install kaggle
New-Item -ItemType Directory -Force data
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
python scripts/train_fraud_model.py
```

| Test-split metric (threshold 0.5) | Result |
| --- | ---: |
| ROC-AUC | 0.9758 |
| PR-AUC | 0.7703 |
| Precision / Recall / F1 | 0.0893 / 0.8919 / 0.1624 |

The scoring API now requires `transaction_id`, `user_id`, `amount`, and all `V1`–`V28` values. The accepted `amount` field is mapped to the model's `Amount` column.

## Scoring Benchmark

Hardware: AMD Ryzen 7 170 with Radeon Graphics (8 cores / 16 logical processors), 15.2 GiB RAM; Windows 11 Home Single Language host with Docker Desktop Linux containers. The fixed script sends 500 requests at concurrency 50, warms up with 20 requests, uses a fixed feature vector, and reports p50/p95/p99 and RPS. The benchmark-only baseline uses Keras `model.predict`, synchronous audit persistence, and Gunicorn's sync worker; set `SCORING_BENCHMARK_BASELINE=1`. The optimized run uses `tf.function`, the inference thread pool, async audit persistence, and the configured gevent workers. The raw outputs are saved in `benchmark-before.txt` and `benchmark-after.txt`.

In this run, optimized p50 decreased by 82.1% and throughput increased 4.77x versus the baseline.

```powershell
docker compose down
$env:SCORING_BENCHMARK_BASELINE = "1"
docker compose up --build -d django-api
docker compose exec -T django-api python manage.py migrate --noinput
docker compose exec redis redis-cli DEL user:benchmark-user:features
docker compose exec -T django-api python /app/scripts/bench_scoring.py | Tee-Object -FilePath benchmark-before.txt

$env:SCORING_BENCHMARK_BASELINE = "0"
docker compose up -d --force-recreate django-api
docker compose exec redis redis-cli DEL user:benchmark-user:features
docker compose exec -T django-api python /app/scripts/bench_scoring.py | Tee-Object -FilePath benchmark-after.txt
docker compose down
```

Keep hardware, endpoint, feature payload, request count, client concurrency, and dependencies fixed. The sync/gevent worker-mode change is part of the server optimization being measured. Record CPU/RAM/OS alongside the output; do not treat historical figures as a before/after comparison.

| Variant | p50 (ms) | p95 (ms) | p99 (ms) | RPS |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`model.predict` + sync audit write) | 1522.3 | 1684.8 | 1740.8 | 31.8 |
| Optimized (`tf.function` + thread pool + async audit write) | 271.9 | 614.6 | 747.1 | 151.6 |

### Prometheus Metrics

The service exposes Prometheus instrumentation for:

- `fraud_scoring_requests_total`: request counts by decision and serving mode.
- `fraud_scoring_latency_seconds`: end-to-end latency histogram.
- `fraud_feature_staleness_seconds`: observed Redis feature age.
- `fraud_scoring_idempotent_replays_total`: replay counter.
- `fraud_circuit_breaker_state`: Redis and PostgreSQL circuit state gauges.

### Structured Phase Timing Logs

The normal scoring path emits JSON timing records with an event name, transaction ID, phase, and duration in milliseconds. Redis lookup and audit dispatch are recorded for every validated request; TensorFlow timing is recorded when inference runs:

```json
{"event":"scoring_phase_timing","transaction_id":"txn-123","phase":"redis_lookup","duration_ms":0.742}
{"event":"scoring_phase_timing","transaction_id":"txn-123","phase":"tensorflow_inference","duration_ms":3.184}
{"event":"scoring_phase_timing","transaction_id":"txn-123","phase":"postgres_audit_dispatch","duration_ms":0.091}
```

These timings distinguish Redis access, actual model execution, and queue submission overhead from client-side connection and scheduling costs.

## Getting Started And Reproducibility

### Prerequisites

- Docker Desktop with Docker Compose.
- Python 3.10 for training, local benchmark, and test commands (matches the TensorFlow 2.15 runtime).
- Kaggle CLI credentials and the dataset for model training.
- Train the model and scaler before starting the Django service; startup intentionally fails without both artifacts.
- Optional: `hey` for an external HTTP load generator.

### Start The Full Stack

From the repository root:

```bash
docker compose up --build
```

The stack includes Kafka, Redis, PostgreSQL, the Django scoring API, and the Spark streaming ingestion worker. The API is available at `http://127.0.0.1:8000`.

### Run The Integration Tests

```bash
python test_pipeline_integration.py
```

The suite covers model inference behavior, sliding-window deduplication, staleness routing, idempotency semantics, circuit-breaker transitions, and JMeter configuration.

### Run The Fixed Benchmark

After the API is healthy:

```bash
python scripts/bench_scoring.py
```

### Inspect Metrics And Logs

Prometheus metrics are available at:

```text
http://127.0.0.1:8000/metrics
```

Filter service logs for phase timings using the `scoring_phase_timing` event. The `transaction_id` field allows a single request to be followed across Redis lookup, inference, and audit dispatch.

## Repository Layout

```text
fraud_pipeline/
├── benchmark_load.py
├── scripts/
│   ├── bench_scoring.py
│   └── train_fraud_model.py
├── models/
│   ├── fraud_model.h5
│   └── scaler.joblib
├── docker-compose.yml
├── Dockerfile.django
├── Dockerfile.spark
├── generate_sample_data.py
├── jmeter_test.jmx
├── requirements.txt
├── spark_ingestion.py
├── test_pipeline_integration.py
├── test_speed.py
└── fraud_service/
    ├── manage.py
    ├── fraud_service/
    │   ├── settings.py
    │   ├── urls.py
    │   ├── asgi.py
    │   └── wsgi.py
    └── scoring/
        ├── apps.py
        ├── models.py
        ├── serializers.py
        ├── throttles.py
        ├── urls.py
        ├── views.py
        └── ml/
            ├── feature_schema.py
            └── inference.py
```

## Production Considerations

The included Docker Compose deployment is a reproducible local and demonstration environment. A production deployment should additionally provide:

1. A highly available PostgreSQL deployment and a durable message or task queue for audit writes that must survive process termination.
2. Redis Cluster or managed Redis with replication, failover, authentication, and encrypted transport.
3. A multi-broker Kafka cluster with replicated topics and durable object-storage checkpoints for Spark.
4. A model registry, versioned rollout process, model integrity checks, and drift monitoring.
5. Prometheus alerting for request errors, latency, circuit state, feature staleness, queue depth, and audit-write failures.
6. Container resource limits sized to the number of Gunicorn workers, TensorFlow inference threads, Redis connections, and database connections.
