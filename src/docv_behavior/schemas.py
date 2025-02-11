"""
Pydantic data contracts for DocV session payloads.

All IP and device fields are intended for synthetic or anonymized POC data only.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class FraudSubtype(str, Enum):
    """Optional fine-grained fraud category for analysis and synthetic generation."""

    timing_only = "timing_only"
    motion_only = "motion_only"
    environment_only = "environment_only"
    combined = "combined"
    none = "none"


class InteractionEvent(BaseModel):
    """A single UI interaction point in the DocV funnel."""

    event_type: Annotated[
        str,
        Field(
            description="Logical event name, e.g. page_view, field_focus, capture_start, retake, submit.",
            examples=["capture_start"],
        ),
    ]
    ts: Annotated[
        datetime,
        Field(description="Event time in UTC (ISO-8601)."),
    ]
    target_id: Annotated[
        Optional[str],
        Field(
            default=None,
            description="Optional stable id for the field or control associated with the event.",
        ),
    ]


class InteractionTiming(BaseModel):
    """
    Session- and step-level timing for DocV.

    Timestamps are wall-clock UTC. Dwell and idle metrics are in seconds unless noted.
    """

    session_start: Annotated[datetime, Field(description="When the DocV session began.")]
    doc_capture_start: Annotated[
        Optional[datetime],
        Field(default=None, description="When the user started the document capture step."),
    ]
    submit_at: Annotated[
        Optional[datetime],
        Field(default=None, description="When the user submitted for verification."),
    ]
    time_on_page_sec: Annotated[
        Optional[float],
        Field(default=None, ge=0, description="Total engaged time on the verification page."),
    ]
    dwell_times_sec: Annotated[
        Optional[Dict[str, float]],
        Field(
            default=None,
            description="Per-step or per-field dwell times keyed by logical name (seconds).",
        ),
    ]
    idle_gaps_sec: Annotated[
        Optional[List[float]],
        Field(
            default=None,
            description="Detected idle gaps between interactions (seconds), longest-first optional.",
        ),
    ]
    events: Annotated[
        list[InteractionEvent],
        Field(
            default_factory=list,
            description="Ordered interaction stream (non-decreasing ts recommended).",
        ),
    ]

    @model_validator(mode="after")
    def _order_and_bounds(self) -> InteractionTiming:
        if self.doc_capture_start and self.doc_capture_start < self.session_start:
            raise ValueError("doc_capture_start must be >= session_start")
        if self.submit_at:
            if self.submit_at < self.session_start:
                raise ValueError("submit_at must be >= session_start")
            if self.doc_capture_start and self.submit_at < self.doc_capture_start:
                raise ValueError("submit_at must be >= doc_capture_start when doc_capture_start is set")
        if self.dwell_times_sec:
            for k, v in self.dwell_times_sec.items():
                if v < 0:
                    raise ValueError(f"dwell_times_sec[{k!r}] must be >= 0")
        if self.idle_gaps_sec:
            for i, g in enumerate(self.idle_gaps_sec):
                if g < 0:
                    raise ValueError(f"idle_gaps_sec[{i}] must be >= 0")
        prev: Optional[datetime] = None
        for ev in self.events:
            if prev and ev.ts < prev:
                raise ValueError("events must be non-decreasing in ts")
            if ev.ts < self.session_start:
                raise ValueError("event ts must be >= session_start")
            prev = ev.ts
        return self


class MotionSample(BaseModel):
    """One sampled point along a pointer or touch path (normalized device coordinates 0–1)."""

    t: Annotated[float, Field(ge=0, description="Seconds since motion segment start.")]
    x: Annotated[float, Field(ge=0, le=1, description="Normalized horizontal position.")]
    y: Annotated[float, Field(ge=0, le=1, description="Normalized vertical position.")]
    pressure: Annotated[
        Optional[float],
        Field(default=None, ge=0, le=1, description="Optional normalized pressure (touch/stylus)."),
    ]


class MotionSummary(BaseModel):
    """
    Aggregated motion statistics (may be produced client-side or by the generator).

    Used when raw samples are omitted or alongside samples for redundancy.
    """

    velocity_mean: Annotated[Optional[float], Field(default=None, ge=0, description="Mean speed (norm coords/sec).")]
    velocity_std: Annotated[Optional[float], Field(default=None, ge=0, description="Speed variability.")]
    acceleration_std: Annotated[Optional[float], Field(default=None, ge=0, description="Acceleration variability.")]
    jitter: Annotated[Optional[float], Field(default=None, ge=0, description="High-frequency positional noise proxy.")]
    direction_changes: Annotated[Optional[int], Field(default=None, ge=0, description="Count of significant heading changes.")]
    path_straightness_ratio: Annotated[
        Optional[float],
        Field(default=None, ge=0, le=1, description="Chord length / path length; 1 is perfectly straight."),
    ]
    sample_count: Annotated[Optional[int], Field(default=None, ge=0, description="Number of raw samples underlying stats.")]
    points_per_second: Annotated[Optional[float], Field(default=None, ge=0, description="Sampling density.")]


class MotionData(BaseModel):
    """
    Motion during DocV (document drag/align, pointer path).

    Bots often exhibit constant velocity, very few samples, or perfectly straight segments.
    """

    is_mobile: Annotated[bool, Field(description="True if session is touch-primary (phone/tablet).")]
    samples: Annotated[
        list[MotionSample],
        Field(default_factory=list, description="Sampled path; may be empty if only summary is sent."),
    ]
    summary: Annotated[
        Optional[MotionSummary],
        Field(default=None, description="Pre-aggregated motion metrics."),
    ]


class IPMetadata(BaseModel):
    """Synthetic IP-derived context (no live threat intel APIs in Phase 1)."""

    ip: Annotated[str, Field(description="Synthetic IPv4/IPv6 string for POC only.")]
    country_code: Annotated[str, Field(min_length=2, max_length=3, description="ISO-like country code (synthetic).")]
    region: Annotated[Optional[str], Field(default=None, description="Synthetic region/state label.")]
    asn: Annotated[int, Field(ge=1, description="Synthetic autonomous system number.")]
    is_datacenter: Annotated[bool, Field(description="Heuristic: IP belongs to hosting/datacenter range.")]
    is_proxy_vpn: Annotated[bool, Field(description="Heuristic: proxy or consumer VPN (synthetic flag).")]


class DeviceContext(BaseModel):
    """Browser / device surface (synthetic UA and hardware hints)."""

    user_agent: Annotated[str, Field(description="Synthetic user-agent string.")]
    os_family: Annotated[str, Field(description="e.g. Windows, macOS, iOS, Android, Linux.")]
    os_version: Annotated[str, Field(description="Marketing or numeric OS version string.")]
    browser_family: Annotated[str, Field(description="e.g. Chrome, Safari, Firefox.")]
    browser_version: Annotated[str, Field(description="Major or full browser version.")]
    device_type: Annotated[Literal["mobile", "desktop", "tablet"], Field(description="Coarse device class.")]
    screen_width: Annotated[int, Field(ge=1, description="CSS pixels width.")]
    screen_height: Annotated[int, Field(ge=1, description="CSS pixels height.")]
    timezone_offset_minutes: Annotated[
        int,
        Field(ge=-840, le=840, description="UTC offset in minutes for the reported local timezone."),
    ]
    languages: Annotated[list[str], Field(min_length=1, description="BCP-47 or simple language tags, priority order.")]
    hardware_concurrency: Annotated[int, Field(ge=1, le=256, description="navigator.hardwareConcurrency analog.")]
    touch_support: Annotated[bool, Field(description="Whether touch input is available / primary.")]

    @field_validator("languages", mode="before")
    @classmethod
    def _strip_langs(cls, v: object) -> object:
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return v


class SessionLabels(BaseModel):
    """
    Training / evaluation labels.

    F1 in this POC is measured on **is_fraudulent_session** (positive = fraudulent/bot-like session).
    """

    is_fraudulent_session: Annotated[
        bool,
        Field(description="True if the session is bot-like or otherwise fraudulent for DocV."),
    ]
    fraud_subtype: Annotated[
        FraudSubtype,
        Field(default=FraudSubtype.none, description="Which signal families dominate the fraud pattern."),
    ]


class DocVSessionPayload(BaseModel):
    """Full session record accepted by the API and emitted by the synthetic generator."""

    session_id: Annotated[str, Field(min_length=1, description="Opaque session identifier.")]
    timing: InteractionTiming
    motion: MotionData
    ip: IPMetadata
    device: DeviceContext
    labels: Optional[SessionLabels] = Field(
        default=None,
        description="Omitted on live score requests; present in exported training rows.",
    )


class ScoreResponse(BaseModel):
    """API response for scoring (Phase 1 stub)."""

    score: float = Field(ge=0, le=1, description="Placeholder risk score in [0, 1].")
    label: str = Field(description="Human-readable disposition for the stub.")
    model_version: str
    latency_ms: float = Field(ge=0, description="Server-side processing time (ms).")
