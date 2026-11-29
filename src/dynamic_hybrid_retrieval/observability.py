"""Structured timing events for coordinator operations."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from uuid import uuid4

from dynamic_hybrid_retrieval.admission import AdmissionGate, Overloaded

LOGGER = logging.getLogger("dynamic_hybrid_retrieval.coordinator")


@contextmanager
def measured_admission(
    gate: AdmissionGate, stage: str, request_id: str, epoch: int
) -> Iterator[None]:
    with ExitStack() as stack:
        with operation(stage, request_id, epoch):
            stack.enter_context(gate.admit())
        yield


def record(
    stage: str,
    started: float,
    request_id: str,
    epoch: int,
    outcome: str,
    shard_id: str | None = None,
) -> None:
    LOGGER.info(
        "coordinator operation",
        extra={
            "stage": stage,
            "duration_ms": (time.monotonic() - started) * 1000,
            "request_id": request_id,
            "topology_epoch": epoch,
            "outcome": outcome,
            "shard_id": shard_id,
        },
    )


@contextmanager
def operation(
    stage: str, request_id: str | None, epoch: int, shard_id: str | None = None
) -> Iterator[str]:
    correlation_id = request_id or uuid4().hex
    started = time.monotonic()
    outcome = "ok"
    try:
        yield correlation_id
    except Overloaded:
        outcome = "overloaded"
        raise
    except Exception:
        outcome = "failed"
        raise
    finally:
        record(stage, started, correlation_id, epoch, outcome, shard_id)
