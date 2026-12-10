"""Thread-safe background Deep Audit manager that persists across Streamlit page switches."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .models import CompanyFullData, UniverseStock
from .scorer import scan_single_company
from .screener_client import ScreenerClient


@dataclass
class BackgroundAuditState:
    running: bool = False
    stop_requested: bool = False
    total: int = 0
    completed: int = 0
    succeeded: int = 0
    failed_syms: list[str] = field(default_factory=list)
    current_symbol: str = ""
    started_at: str = ""
    finished_at: str = ""


class BackgroundAuditManager:
    """Runs Screener.in deep audits on a daemon thread so page navigation never interrupts them."""

    def __init__(self, cache_path: str = "data/sme_cache.db") -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self.state = BackgroundAuditState()
        self.completed_bundles: dict[str, CompanyFullData] = {}
        self._thread: threading.Thread | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self.state.running

    def snapshot(self) -> tuple[BackgroundAuditState, dict[str, CompanyFullData]]:
        with self._lock:
            st_copy = BackgroundAuditState(
                running=self.state.running,
                stop_requested=self.state.stop_requested,
                total=self.state.total,
                completed=self.state.completed,
                succeeded=self.state.succeeded,
                failed_syms=list(self.state.failed_syms),
                current_symbol=self.state.current_symbol,
                started_at=self.state.started_at,
                finished_at=self.state.finished_at,
            )
            bundles_copy = dict(self.completed_bundles)
        return st_copy, bundles_copy

    def request_stop(self) -> None:
        with self._lock:
            if self.state.running:
                self.state.stop_requested = True

    def start_batch(
        self,
        items: list[UniverseStock],
        chart_days: int = 365,
        force_refresh: bool = False,
    ) -> bool:
        with self._lock:
            if self.state.running or not items:
                return False
            self.state = BackgroundAuditState(
                running=True,
                stop_requested=False,
                total=len(items),
                completed=0,
                succeeded=0,
                failed_syms=[],
                current_symbol=items[0].symbol,
                started_at=datetime.now().strftime("%H:%M:%S"),
                finished_at="",
            )

        def _worker() -> None:
            client = ScreenerClient(
                cache_path=self.cache_path, min_request_interval_sec=0.4
            )
            try:
                for item in items:
                    with self._lock:
                        if self.state.stop_requested:
                            break
                        self.state.current_symbol = f"{item.name} ({item.symbol})"
                    try:
                        b = scan_single_company(
                            client, item, chart_days=chart_days, force_refresh=force_refresh
                        )
                        with self._lock:
                            self.completed_bundles[b.symbol] = b
                            self.state.succeeded += 1
                    except Exception:
                        with self._lock:
                            self.state.failed_syms.append(item.symbol)
                    finally:
                        with self._lock:
                            self.state.completed += 1
            finally:
                with self._lock:
                    self.state.running = False
                    self.state.current_symbol = ""
                    self.state.finished_at = datetime.now().strftime("%H:%M:%S")

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return True
