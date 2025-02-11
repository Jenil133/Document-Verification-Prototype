from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from docv_behavior.schemas import FraudSubtype
from docv_behavior.synthetic import SyntheticConfig, generate_session, generate_split_files, iter_sessions


def test_generator_reproducible() -> None:
    cfg = SyntheticConfig(seed=7, fraud_fraction=0.3)
    a = list(iter_sessions(cfg, 500))
    b = list(iter_sessions(cfg, 500))
    assert [r.model_dump(mode="json") for r in a] == [r.model_dump(mode="json") for r in b]


def test_generator_at_least_10k_and_labels() -> None:
    cfg = SyntheticConfig(seed=0, fraud_fraction=0.5)
    rows = list(iter_sessions(cfg, 10_000))
    assert len(rows) == 10_000
    frauds = sum(1 for r in rows if r.labels and r.labels.is_fraudulent_session)
    assert 4700 < frauds < 5300  # binomial noise around 5000


def test_fraud_subtypes_present() -> None:
    cfg = SyntheticConfig(seed=123, fraud_fraction=1.0)
    kinds = {r.labels.fraud_subtype for r in iter_sessions(cfg, 800) if r.labels}
    assert FraudSubtype.combined in kinds


def test_split_writes_manifest(tmp_path: Path) -> None:
    cfg = SyntheticConfig(seed=3, fraud_fraction=0.4)
    paths = generate_split_files(tmp_path, n=2000, cfg=cfg)
    assert Path(paths["manifest"]).exists()
    man = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
    assert man["n_total"] == 2000
    assert man["n_train"] + man["n_val"] + man["n_test"] == 2000


def test_generate_session_explicit_subtype() -> None:
    rng = np.random.default_rng(0)
    s = generate_session(rng, session_index=1, fraudulent=True, subtype=FraudSubtype.motion_only)
    assert s.labels is not None
    assert s.labels.is_fraudulent_session
    assert s.labels.fraud_subtype == FraudSubtype.motion_only
