"""
Synthetic DocV session generator for Phase 1.

Produces labeled JSON-serializable rows for train/val/test. All IPs and UAs are fake.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Literal, Optional, cast

import numpy as np
import pandas as pd

from docv_behavior.schemas import (
    DeviceContext,
    DocVSessionPayload,
    FraudSubtype,
    InteractionEvent,
    InteractionTiming,
    IPMetadata,
    MotionData,
    MotionSample,
    MotionSummary,
    SessionLabels,
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Controls dataset shape and randomness."""

    seed: int = 42
    fraud_fraction: float = 0.5
    """Fraction of rows with is_fraudulent_session=True (approximate)."""


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _motion_summary_from_samples(samples: list[MotionSample]) -> Optional[MotionSummary]:
    if len(samples) < 2:
        return None
    pts = np.array([[s.t, s.x, s.y] for s in samples], dtype=np.float64)
    dt = np.diff(pts[:, 0])
    dx = np.diff(pts[:, 1])
    dy = np.diff(pts[:, 2])
    # Avoid div by zero
    dt_safe = np.where(dt > 1e-6, dt, np.nan)
    speed = np.sqrt(dx * dx + dy * dy) / dt_safe
    speed = speed[np.isfinite(speed)]
    if speed.size == 0:
        return None
    vel_mean = float(np.mean(speed))
    vel_std = float(np.std(speed))
    # Acceleration magnitude from speed diffs
    if speed.size >= 2:
        a = np.abs(np.diff(speed)) / dt_safe[1 : speed.size + 1]
        a = a[np.isfinite(a)]
        acc_std = float(np.std(a)) if a.size else 0.0
    else:
        acc_std = 0.0
    # Jitter: mean perpendicular deviation from chord (very rough)
    chord = np.linalg.norm(pts[-1, 1:3] - pts[0, 1:3])
    path_len = float(np.sum(np.sqrt(dx * dx + dy * dy)))
    straight = _clip01(chord / path_len) if path_len > 1e-9 else 1.0
    # Direction changes: angle between successive segments
    angles = []
    for i in range(1, len(dx)):
        v0 = np.array([dx[i - 1], dy[i - 1]], dtype=np.float64)
        v1 = np.array([dx[i], dy[i]], dtype=np.float64)
        n0 = np.linalg.norm(v0)
        n1 = np.linalg.norm(v1)
        if n0 < 1e-9 or n1 < 1e-9:
            continue
        c = float(np.clip(np.dot(v0, v1) / (n0 * n1), -1.0, 1.0))
        angles.append(math.acos(c))
    dir_changes = sum(1 for ang in angles if ang > math.radians(25))
    duration = float(pts[-1, 0] - pts[0, 0])
    pps = (len(samples) - 1) / duration if duration > 1e-6 else float(len(samples))
    jitter = float(np.mean(np.sqrt(dx * dx + dy * dy))) if dx.size else 0.0
    return MotionSummary(
        velocity_mean=vel_mean,
        velocity_std=vel_std,
        acceleration_std=acc_std,
        jitter=jitter,
        direction_changes=int(dir_changes),
        path_straightness_ratio=straight,
        sample_count=len(samples),
        points_per_second=float(pps),
    )


def _human_motion(rng: np.random.Generator, is_mobile: bool) -> MotionData:
    n = int(rng.integers(45, 130))
    dur = float(rng.uniform(4.0, 22.0))
    t = np.linspace(0.0, dur, n)
    x0, y0 = float(rng.uniform(0.15, 0.35)), float(rng.uniform(0.15, 0.35))
    x1, y1 = float(rng.uniform(0.65, 0.9)), float(rng.uniform(0.65, 0.9))
    base_x = np.linspace(x0, x1, n) + rng.normal(0.0, 0.018, size=n).cumsum() * 0.05
    base_y = np.linspace(y0, y1, n) + rng.normal(0.0, 0.018, size=n).cumsum() * 0.05
    base_x = np.clip(base_x, 0.0, 1.0)
    base_y = np.clip(base_y, 0.0, 1.0)
    samples = [MotionSample(t=float(t[i]), x=float(base_x[i]), y=float(base_y[i])) for i in range(n)]
    summary = _motion_summary_from_samples(samples)
    return MotionData(is_mobile=is_mobile, samples=samples, summary=summary)


def _bot_motion(rng: np.random.Generator, is_mobile: bool, straight: bool) -> MotionData:
    n = int(rng.integers(5, 16))
    dur = float(rng.uniform(0.4, 2.5))
    t = np.linspace(0.0, dur, n)
    if straight:
        x = np.linspace(float(rng.uniform(0.05, 0.2)), float(rng.uniform(0.8, 0.95)), n)
        y = np.linspace(float(rng.uniform(0.4, 0.6)), float(rng.uniform(0.4, 0.6)), n)
    else:
        x = np.linspace(0.1, 0.9, n)
        y = 0.5 + 0.05 * np.sin(np.linspace(0, 3, n))
    samples = [MotionSample(t=float(t[i]), x=float(x[i]), y=float(y[i])) for i in range(n)]
    summary = _motion_summary_from_samples(samples)
    return MotionData(is_mobile=is_mobile, samples=samples, summary=summary)


def _synthetic_ip(rng: np.random.Generator, *, datacenter: bool, vpn: bool) -> IPMetadata:
    a, b, c, d = (int(rng.integers(1, 223)) for _ in range(4))
    cc = ["US", "GB", "DE", "IN", "BR", "CA", "FR", "JP"][int(rng.integers(0, 8))]
    asn = int(rng.integers(1_000, 64_000))
    if datacenter:
        asn = int(rng.choice([16509, 15169, 8075, 14061]))  # synthetic “hosting-like” ASNs
    return IPMetadata(
        ip=f"{a}.{b}.{c}.{d}",
        country_code=cc,
        region=f"RG-{int(rng.integers(1, 99))}",
        asn=asn,
        is_datacenter=datacenter,
        is_proxy_vpn=vpn,
    )


def _synthetic_device(
    rng: np.random.Generator,
    *,
    mobile: bool,
    ua_mismatch: bool,
) -> DeviceContext:
    if mobile:
        os_f, os_v = "Android", "14"
        br, br_v = "Chrome", "120.0.0.0"
        dt: str = "mobile"
        touch = True
        w, h = int(rng.choice([390, 412, 430])), int(rng.choice([844, 915, 932]))
        ua = f"Mozilla/5.0 (Linux; Android {os_v}; Mobile) AppleWebKit/537.36 (KHTML, like Gecko) {br}/{br_v} Mobile Safari/537.36"
    else:
        os_f, os_v = ("macOS", "14.2") if rng.random() < 0.5 else ("Windows", "11")
        br, br_v = "Chrome", "120.0.0.0"
        dt = "desktop"
        touch = False
        w, h = 1920, 1080
        ua = f"Mozilla/5.0 ({os_f}; {os_v}) AppleWebKit/537.36 (KHTML, like Gecko) {br}/{br_v} Safari/537.36"
    if ua_mismatch:
        # Datacenter bot claiming a phone UA on “desktop” geometry (or inverse)
        ua = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Mobile/15E148 Safari/604.1"
        dt = "desktop"
        touch = False
        w, h = 1280, 720
    langs = ["en-US", "en"][ : int(rng.integers(1, 3))]
    return DeviceContext(
        user_agent=ua,
        os_family=os_f,
        os_version=os_v,
        browser_family=br,
        browser_version=br_v,
        device_type=cast(Literal["mobile", "desktop", "tablet"], dt),
        screen_width=w,
        screen_height=h,
        timezone_offset_minutes=int(rng.integers(-480, 480)),
        languages=langs,
        hardware_concurrency=int(rng.integers(4, 17)),
        touch_support=touch,
    )


def _human_timing(rng: np.random.Generator, session_start: datetime) -> InteractionTiming:
    total = float(rng.uniform(40.0, 260.0))
    # doc_capture_start must be <= submit_at (schema); keep several seconds before submit
    doc_delay_hi = min(45.0, max(3.0, total - 5.0))
    doc_delay = float(rng.uniform(3.0, doc_delay_hi))
    capture = float(rng.uniform(8.0, 120.0))
    submit_at = session_start + timedelta(seconds=total)
    doc_capture_start = session_start + timedelta(seconds=doc_delay)
    dwell = {
        "welcome": float(rng.uniform(2, 18)),
        "capture": float(capture),
        "review": float(rng.uniform(3, 40)),
    }
    gaps = [float(rng.uniform(0.5, 8.0)) for _ in range(int(rng.integers(2, 7)))]
    n_events = int(rng.integers(10, 28))
    events: list[InteractionEvent] = []
    types = ["page_view", "permission_prompt", "field_focus", "capture_start", "retake", "submit"]
    ev_ts = session_start + timedelta(seconds=float(rng.uniform(1.0, 6.0)))
    for i in range(n_events):
        et = types[int(rng.integers(0, len(types)))]
        delta = float(rng.uniform(0.8, max(1.0, (total - 5.0) / max(1, n_events - 1))))
        ev_ts = ev_ts + timedelta(seconds=delta)
        if ev_ts > submit_at - timedelta(seconds=0.5):
            ev_ts = submit_at - timedelta(seconds=0.5)
        events.append(
            InteractionEvent(
                event_type=et,
                ts=ev_ts,
                target_id=f"f{int(rng.integers(0, 6))}" if rng.random() < 0.4 else None,
            )
        )
    events.sort(key=lambda e: e.ts)
    return InteractionTiming(
        session_start=session_start,
        doc_capture_start=doc_capture_start,
        submit_at=submit_at,
        time_on_page_sec=total,
        dwell_times_sec=dwell,
        idle_gaps_sec=sorted(gaps, reverse=True),
        events=events,
    )


def _bot_timing(rng: np.random.Generator, session_start: datetime, compressed: bool) -> InteractionTiming:
    total = float(rng.uniform(2.5, 18.0)) if compressed else float(rng.uniform(25.0, 70.0))
    doc_delay = float(rng.uniform(0.1, 1.5))
    submit_at = session_start + timedelta(seconds=total)
    doc_capture_start = session_start + timedelta(seconds=doc_delay)
    dwell = {"welcome": float(rng.uniform(0.05, 0.6)), "capture": float(rng.uniform(0.4, 4.0)), "review": float(rng.uniform(0.05, 0.8))}
    gaps = [float(rng.uniform(0.0, 0.15)) for _ in range(int(rng.integers(3, 8)))]
    n_events = int(rng.integers(4, 10))
    events = []
    ev_ts = session_start + timedelta(seconds=0.05)
    for i in range(n_events):
        et = ["page_view", "capture_start", "submit"][min(i, 2)]
        ev_ts = ev_ts + timedelta(seconds=float(rng.uniform(0.05, max(0.05, total / max(2, n_events)))))
        if ev_ts > submit_at - timedelta(seconds=0.05):
            ev_ts = submit_at - timedelta(seconds=0.05)
        events.append(InteractionEvent(event_type=et, ts=ev_ts, target_id=None))
    events.sort(key=lambda e: e.ts)
    return InteractionTiming(
        session_start=session_start,
        doc_capture_start=doc_capture_start,
        submit_at=submit_at,
        time_on_page_sec=total,
        dwell_times_sec=dwell,
        idle_gaps_sec=sorted(gaps, reverse=True),
        events=events,
    )


def generate_session(
    rng: np.random.Generator,
    *,
    session_index: int,
    fraudulent: bool,
    subtype: Optional[FraudSubtype] = None,
) -> DocVSessionPayload:
    """
    Build one synthetic session. When ``fraudulent`` is True, ``subtype`` guides which axes are bot-like.
    If subtype is None for a fraudulent row, it is chosen at random.
    """
    base = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=int(session_index * 17))
    session_id = f"syn-{session_index:08d}"

    if not fraudulent:
        mobile = bool(rng.random() < 0.55)
        timing = _human_timing(rng, base)
        motion = _human_motion(rng, mobile)
        ip = _synthetic_ip(rng, datacenter=bool(rng.random() < 0.08), vpn=bool(rng.random() < 0.06))
        device = _synthetic_device(rng, mobile=mobile, ua_mismatch=False)
        labels = SessionLabels(is_fraudulent_session=False, fraud_subtype=FraudSubtype.none)
        return DocVSessionPayload(session_id=session_id, timing=timing, motion=motion, ip=ip, device=device, labels=labels)

    if subtype is None:
        r = float(rng.random())
        if r < 0.2:
            subtype = FraudSubtype.timing_only
        elif r < 0.4:
            subtype = FraudSubtype.motion_only
        elif r < 0.6:
            subtype = FraudSubtype.environment_only
        else:
            subtype = FraudSubtype.combined

    mobile = bool(rng.random() < 0.45)
    datacenter = subtype in (FraudSubtype.environment_only, FraudSubtype.combined) or bool(rng.random() < 0.35)
    vpn = subtype in (FraudSubtype.environment_only, FraudSubtype.combined) or bool(rng.random() < 0.35)
    ua_mismatch = subtype in (FraudSubtype.environment_only, FraudSubtype.combined) and bool(rng.random() < 0.55)

    if subtype == FraudSubtype.timing_only:
        timing = _bot_timing(rng, base, compressed=True)
        motion = _human_motion(rng, mobile)
        ip = _synthetic_ip(rng, datacenter=False, vpn=False)
        device = _synthetic_device(rng, mobile=mobile, ua_mismatch=False)
    elif subtype == FraudSubtype.motion_only:
        timing = _human_timing(rng, base)
        motion = _bot_motion(rng, mobile, straight=True)
        ip = _synthetic_ip(rng, datacenter=False, vpn=False)
        device = _synthetic_device(rng, mobile=mobile, ua_mismatch=False)
    elif subtype == FraudSubtype.environment_only:
        timing = _human_timing(rng, base)
        motion = _human_motion(rng, mobile)
        ip = _synthetic_ip(rng, datacenter=True, vpn=True)
        device = _synthetic_device(rng, mobile=mobile, ua_mismatch=ua_mismatch)
    else:  # combined
        timing = _bot_timing(rng, base, compressed=True)
        motion = _bot_motion(rng, mobile, straight=True)
        ip = _synthetic_ip(rng, datacenter=True, vpn=True)
        device = _synthetic_device(rng, mobile=mobile, ua_mismatch=True)

    labels = SessionLabels(is_fraudulent_session=True, fraud_subtype=subtype)
    return DocVSessionPayload(session_id=session_id, timing=timing, motion=motion, ip=ip, device=device, labels=labels)


def iter_sessions(cfg: SyntheticConfig, n: int) -> Iterator[DocVSessionPayload]:
    rng = np.random.default_rng(cfg.seed)
    fraud_flags = rng.random(n) < cfg.fraud_fraction
    for i in range(n):
        yield generate_session(rng, session_index=i, fraudulent=bool(fraud_flags[i]))


def write_jsonl(path: Path, sessions: list[DocVSessionPayload]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in sessions:
            f.write(json.dumps(row.model_dump(mode="json"), separators=(",", ":")) + "\n")


def write_csv(path: Path, sessions: list[DocVSessionPayload]) -> None:
    """One row per session; full payload in ``payload_json`` for Phase 2 ingestion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in sessions:
        assert row.labels is not None
        rows.append(
            {
                "session_id": row.session_id,
                "is_fraudulent_session": row.labels.is_fraudulent_session,
                "fraud_subtype": row.labels.fraud_subtype.value,
                "payload_json": json.dumps(row.model_dump(mode="json"), separators=(",", ":")),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def train_val_test_split(
    sessions: list[DocVSessionPayload],
    *,
    seed: int,
    train: float = 0.7,
    val: float = 0.15,
    test: float = 0.15,
) -> tuple[list[DocVSessionPayload], list[DocVSessionPayload], list[DocVSessionPayload]]:
    if not math.isclose(train + val + test, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("train + val + test must sum to 1.0")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(sessions))
    rng.shuffle(idx)
    n = len(sessions)
    n_train = int(train * n)
    n_val = int(val * n)
    n_test = n - n_train - n_val
    splits = idx[:n_train], idx[n_train : n_train + n_val], idx[n_train + n_val : n_train + n_val + n_test]
    ar = np.array(sessions, dtype=object)
    return ar[splits[0]].tolist(), ar[splits[1]].tolist(), ar[splits[2]].tolist()


def generate_split_files(
    out_dir: Path,
    *,
    n: int,
    cfg: SyntheticConfig,
) -> dict[str, str]:
    """
    Write train/val/test JSONL + CSV copies + manifest. Returns paths as strings.
    """
    all_rows = list(iter_sessions(cfg, n))
    train, val, test = train_val_test_split(all_rows, seed=cfg.seed + 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, subset in ("train", train), ("val", val), ("test", test):
        pj = out_dir / f"{name}.jsonl"
        pc = out_dir / f"{name}.csv"
        write_jsonl(pj, subset)
        write_csv(pc, subset)
        paths[f"{name}_jsonl"] = str(pj.resolve())
        paths[f"{name}_csv"] = str(pc.resolve())
    manifest = {
        "n_total": n,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "seed": cfg.seed,
        "fraud_fraction": cfg.fraud_fraction,
        "label_definition": "F1 positive class = is_fraudulent_session (bot-like / fraudulent DocV session).",
        "files": paths,
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths["manifest"] = str(mp.resolve())
    return paths
