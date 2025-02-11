# DocV Behavioral Intelligence Prototype

Initial work on this repository began **3 February 2025**.

Phase 1 delivers a runnable **FastAPI** service, **Pydantic** session contracts (interaction timing, motion, IP metadata, device context), a **reproducible synthetic dataset** generator (JSONL + CSV + train/val/test splits), and tests.

## Label definition (F1 in later phases)

The training/evaluation positive class is **`is_fraudulent_session`** on exported rows: a session that is **bot-like or otherwise fraudulent** for document verification. Human traffic is `false`. See `SessionLabels` in `src/docv_behavior/schemas.py`.

## Setup

Requires **Python 3.9+** (3.10+ recommended).

```bash
cd path/to/Document-Verification-Prototype
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -e ".[dev]"
```

## Run the API

```bash
export PYTHONPATH=src
uvicorn docv_behavior.main:app --reload --host 0.0.0.0 --port 8000
```

- `GET http://127.0.0.1:8000/health` — liveness
- `POST http://127.0.0.1:8000/score` — accepts a full `DocVSessionPayload` (see OpenAPI at `/docs`). Phase 1 returns a **stub** score (`0.5`). Optional header: `X-Correlation-ID`.

Example:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -H "X-Correlation-ID: demo-1" \
  -d @tests/fixtures/human_session.json
```

## Generate synthetic data (≥10k rows)

After `pip install -e ".[dev]"`, you can run:

```bash
python scripts/generate_dataset.py --out-dir data/synthetic --n 10000 --seed 42 --fraud-fraction 0.5
```

Or without installing the package:

```bash
PYTHONPATH=src python scripts/generate_dataset.py --out-dir data/synthetic --n 10000 --seed 42 --fraud-fraction 0.5
```

Outputs `train.jsonl`, `val.jsonl`, `test.jsonl`, matching CSVs with a `payload_json` column, and `manifest.json`.

## Tests

```bash
pytest
```

## Privacy

All IPs, user agents, and locations in fixtures and the generator are **synthetic**. Do not log real PII in production.
