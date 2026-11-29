"""Bound active and waiting coordinator requests."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore


class Overloaded(RuntimeError):
    """The request could not acquire capacity within its wait budget."""


class AdmissionGate:
    def __init__(self, active: int, waiting: int, *, timeout_seconds: float) -> None:
        if active < 1 or waiting < 0:
            raise ValueError("active must be positive and waiting must be nonnegative")
        if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError("timeout must be finite and nonnegative")
        self._capacity = BoundedSemaphore(active + waiting)
        self._active = BoundedSemaphore(active)
        self._timeout = timeout_seconds

    @contextmanager
    def admit(self) -> Iterator[None]:
        if not self._capacity.acquire(blocking=False):
            raise Overloaded("request capacity exhausted")
        try:
            if not self._active.acquire(timeout=self._timeout):
                raise Overloaded("request wait budget exhausted")
            try:
                yield
            finally:
                self._active.release()
        finally:
            self._capacity.release()
