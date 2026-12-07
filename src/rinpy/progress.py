# -*- coding: utf-8 -*-
"""
Progress tracking utilities for RinPy (CLI progress bar + GUI callback support).
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - optional fallback
    _tqdm = None


class ProcessCancelledError(Exception):
    """Raised when a running RinPy process is cancelled via cancel_event."""


@dataclass
class ProgressEvent:
    """Structured progress update emitted during RINProcess or NetworkComparator runs."""

    module: str
    current_item: int
    total_items: int
    item_name: str
    stage: str
    stage_index: int
    total_stages: int
    overall_fraction: float
    elapsed_seconds: float
    eta_seconds: Optional[float]
    message: str = ""


ProgressCallback = Callable[[ProgressEvent], None]


class _TqdmSafeStreamHandler(logging.StreamHandler):
    """StreamHandler wrapper that routes log lines through tqdm.write when active."""

    def __init__(self, wrapped_handler: logging.StreamHandler):
        super().__init__(wrapped_handler.stream)
        self._wrapped = wrapped_handler
        self.setLevel(wrapped_handler.level)
        if wrapped_handler.formatter:
            self.setFormatter(wrapped_handler.formatter)
        for flt in wrapped_handler.filters:
            self.addFilter(flt)

    def emit(self, record: logging.LogRecord) -> None:
        if _tqdm is None:
            self._wrapped.emit(record)
            return
        try:
            msg = self.format(record)
            _tqdm.write(msg, file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


class ProgressTracker:
    """
    Manages step-level and item-level progress reporting for CLI (tqdm/console)
    and external callers such as GUIs (via progress_callback).
    """

    def __init__(
        self,
        module: str,
        total_items: int = 0,
        stages_per_item: int = 1,
        progress_callback: Optional[ProgressCallback] = None,
        show_progress: bool = True,
        cancel_event=None,
    ) -> None:
        self.module = module
        self.total_items = max(0, int(total_items))
        self.stages_per_item = max(1, int(stages_per_item))
        self.progress_callback = progress_callback
        self.show_progress = bool(show_progress)
        self.cancel_event = cancel_event

        self._start_time: float = time.perf_counter()
        self._bar = None
        self._completed_units: int = 0
        self._total_units: int = self.total_items * self.stages_per_item
        self._swapped_handlers: list[tuple[logging.Logger, logging.Handler, logging.Handler]] = []

    def check_cancelled(self) -> None:
        """Raise ProcessCancelledError if cancellation was requested."""
        if self.cancel_event is None:
            return
        is_set = getattr(self.cancel_event, "is_set", None)
        if callable(is_set) and is_set():
            raise ProcessCancelledError(f"{self.module} was cancelled by user.")
        if callable(self.cancel_event) and not callable(is_set) and self.cancel_event():
            raise ProcessCancelledError(f"{self.module} was cancelled by user.")

    def start(self, total_items: Optional[int] = None, stages_per_item: Optional[int] = None) -> None:
        """Initialize timing and optional terminal progress bar."""
        if total_items is not None:
            self.total_items = max(0, int(total_items))
        if stages_per_item is not None:
            self.stages_per_item = max(1, int(stages_per_item))

        self._start_time = time.perf_counter()
        self._completed_units = 0
        self._total_units = max(1, self.total_items * self.stages_per_item)

        if self.show_progress and _tqdm is not None:
            self._install_tqdm_logging_bridge()
            self._bar = _tqdm(
                total=self._total_units,
                desc=self.module,
                unit="step",
                dynamic_ncols=True,
                leave=True,
                file=sys.stderr,
            )

    def _install_tqdm_logging_bridge(self) -> None:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if type(handler) is logging.StreamHandler:
                safe_handler = _TqdmSafeStreamHandler(handler)
                root_logger.removeHandler(handler)
                root_logger.addHandler(safe_handler)
                self._swapped_handlers.append((root_logger, handler, safe_handler))

    def _restore_logging_handlers(self) -> None:
        for logger, orig_handler, safe_handler in self._swapped_handlers:
            logger.removeHandler(safe_handler)
            logger.addHandler(orig_handler)
        self._swapped_handlers.clear()

    def update(
        self,
        current_item: int,
        item_name: str,
        stage: str,
        stage_index: int,
        total_stages: Optional[int] = None,
        advance: int = 0,
        message: str = "",
    ) -> ProgressEvent:
        """Emit a progress update and refresh the terminal bar if enabled."""
        self.check_cancelled()

        stages_total = total_stages if total_stages is not None else self.stages_per_item
        if advance > 0:
            self._completed_units = min(self._total_units, self._completed_units + advance)

        elapsed = time.perf_counter() - self._start_time
        fraction = min(1.0, self._completed_units / self._total_units) if self._total_units > 0 else 0.0
        eta: Optional[float] = None
        if 0.0 < fraction < 1.0:
            eta = elapsed * (1.0 - fraction) / fraction
        elif fraction >= 1.0:
            eta = 0.0

        event = ProgressEvent(
            module=self.module,
            current_item=current_item,
            total_items=self.total_items,
            item_name=item_name,
            stage=stage,
            stage_index=stage_index,
            total_stages=stages_total,
            overall_fraction=fraction,
            elapsed_seconds=elapsed,
            eta_seconds=eta,
            message=message,
        )

        if self.show_progress:
            label = f"[{current_item}/{self.total_items}] {item_name} | {stage}" if self.total_items > 0 else f"{self.module} | {stage}"
            if self._bar is not None:
                self._bar.set_description_str(label, refresh=False)
                if advance > 0:
                    self._bar.update(advance)
                else:
                    self._bar.refresh()
            else:
                pct = int(fraction * 100)
                eta_txt = f"ETA {eta:.1f}s" if eta is not None else ""
                print(f"\r{label} ({pct}%) {eta_txt}", end="", flush=True, file=sys.stderr)

        if self.progress_callback is not None:
            try:
                self.progress_callback(event)
            except Exception as exc:
                logging.debug(f"Progress callback raised an exception: {exc}")

        return event

    def finish(self, message: str = "Completed") -> None:
        """Complete and close the progress bar cleanly."""
        elapsed = time.perf_counter() - self._start_time
        remaining = max(0, self._total_units - self._completed_units)
        self._completed_units = self._total_units

        if self._bar is not None:
            if remaining > 0:
                self._bar.update(remaining)
            self._bar.set_description_str(f"{self.module} | {message}", refresh=True)
            self._bar.close()
            self._bar = None
            self._restore_logging_handlers()
        elif self.show_progress:
            print(f"\r{self.module} | {message} (100%) [{elapsed:.1f}s]", file=sys.stderr)

        if self.progress_callback is not None:
            event = ProgressEvent(
                module=self.module,
                current_item=self.total_items,
                total_items=self.total_items,
                item_name="",
                stage=message,
                stage_index=self.stages_per_item,
                total_stages=self.stages_per_item,
                overall_fraction=1.0,
                elapsed_seconds=elapsed,
                eta_seconds=0.0,
                message=message,
            )
            try:
                self.progress_callback(event)
            except Exception as exc:
                logging.debug(f"Progress callback raised an exception on finish: {exc}")

    def close(self) -> None:
        """Close resources without forcing 100% completion (e.g., on error or cancel)."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        self._restore_logging_handlers()
