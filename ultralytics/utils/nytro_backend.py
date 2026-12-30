"""Optional Nytro AOT-verified kernel backend integration for Ultralytics.

Controlled via the ``ULTRALYTICS_USE_NYTRO`` environment variable:
- ``auto`` (default): enable automatically when ``nytro`` is installed.
- ``1`` / ``true`` / ``yes`` / ``on``: force enable (falls back cleanly if ``nytro`` is not installed).
- ``0`` / ``false`` / ``no`` / ``off``: disable completely (stock Ultralytics paths).
"""

from __future__ import annotations

import os
from typing import Any

_NYTRO_AVAILABLE: bool | None = None
_VISION_MOD: Any = None
_STATS_MOD: Any = None


def _probe_nytro() -> bool:
    global _NYTRO_AVAILABLE
    if _NYTRO_AVAILABLE is None:
        try:
            import nytro  # noqa: F401

            _NYTRO_AVAILABLE = True
        except Exception:
            _NYTRO_AVAILABLE = False
    return _NYTRO_AVAILABLE


def nytro_enabled() -> bool:
    """Return True when Nytro acceleration is installed and enabled."""
    flag = os.environ.get("ULTRALYTICS_USE_NYTRO", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return _probe_nytro()


def get_vision() -> Any:
    """Lazily import and return ``nytro.stdlib.vision``."""
    global _VISION_MOD
    if _VISION_MOD is None:
        from nytro.stdlib import vision

        _VISION_MOD = vision
    return _VISION_MOD


def get_stats() -> Any:
    """Lazily import and return ``nytro.stdlib.stats``."""
    global _STATS_MOD
    if _STATS_MOD is None:
        from nytro.stdlib import stats

        _STATS_MOD = stats
    return _STATS_MOD
