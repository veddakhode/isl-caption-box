"""Optional strict versioned signer consent gate for capture playback.

This gate verifies operator-provided records, not legal rights or linguistic
quality. Built-in baseline previews are unaffected. Already-exported plans
cannot be recalled; the operator must remove revoked assets/derived exports.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Mapping

from .qa_governance import ConsentLedger


class RuntimeConsentGate:
    def __init__(self):
        raw_path = os.environ.get("ISL_CONSENT_LEDGER", "").strip()
        self.path = Path(raw_path) if raw_path else None
        self.strict = bool(raw_path) or os.environ.get("ISL_REQUIRE_CONSENT_LEDGER") == "1"
        self._lock = threading.Lock()
        self._stamp: tuple[int, int, int] | None = None
        self._ledger: ConsentLedger | None = None

    def denial(self, item: Mapping[str, Any], *, dataset: str, license: str,
               require_commercial: bool) -> str | None:
        custom = dataset.lower().replace("_", "-") in {"custom-studio", "custom-fingerspelling"}
        consented_license = license.strip().lower() in {"consented-commercial", "custom-consented-commercial"}
        if not (self.strict or custom or consented_license or item.get("signer_id") or item.get("consent_version")):
            return None
        if not isinstance(item.get("signer_id"), str) or not item["signer_id"].strip() or not isinstance(item.get("consent_version"), str) or not item["consent_version"].strip():
            return "missing explicit signer consent identity or version"
        if self.path is None:
            return "no runtime consent ledger configured"
        with self._lock:
            try:
                stat = self.path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                if self._ledger is None or self._stamp != stamp:
                    # Clear any previous approved snapshot before opening a changed file.
                    self._ledger = None
                    self._stamp = None
                    self._ledger = ConsentLedger.load(self.path)
                    self._stamp = stamp
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                self._ledger = None
                self._stamp = None
                return "runtime consent ledger missing or invalid"
            ok, reason, _ = self._ledger.evaluate_entry(item, require_commercial=require_commercial)
            return None if ok else (reason or "consent denied")
