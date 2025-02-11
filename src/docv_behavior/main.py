"""
FastAPI application — Phase 1: health + stub scoring.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Annotated, Optional

from fastapi import FastAPI, Header, Request

from docv_behavior import __version__
from docv_behavior.schemas import DocVSessionPayload, ScoreResponse

logger = logging.getLogger("docv_behavior")
logging.basicConfig(level=logging.INFO, format="%(message)s")

app = FastAPI(
    title="DocV Behavioral Intelligence Prototype",
    version=__version__,
    description="Phase 1: session schemas, synthetic data, stub /score.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/score", response_model=ScoreResponse)
def score_session(
    request: Request,
    payload: DocVSessionPayload,
    x_correlation_id: Annotated[Optional[str], Header(alias="X-Correlation-ID")] = None,
) -> ScoreResponse:
    """
    Score a DocV session. Phase 1 returns a fixed placeholder; Phase 3 loads sklearn pipeline.
    """
    cid = x_correlation_id or str(uuid.uuid4())
    t0 = time.perf_counter()
    logger.info(
        "score_request session_id=%s correlation_id=%s path=%s",
        payload.session_id,
        cid,
        request.url.path,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ScoreResponse(
        score=0.5,
        label="stub:not_evaluated",
        model_version="stub/phase1",
        latency_ms=latency_ms,
    )
