"""Dates relatives Indeed → ISO (SPEC §5.3).

Référence : scan_date = mtime du fichier indeed-catinfo.json (stockée en meta).
"""
from __future__ import annotations

import logging
import re
from datetime import date, timedelta

logger = logging.getLogger(__name__)

_RE_FLOOR30 = re.compile(r"il y a\s*30\+\s*jours?", re.IGNORECASE)
_RE_DAYS = re.compile(r"il y a\s*(\d+)\s*jours?", re.IGNORECASE)
_RE_TODAY = re.compile(r"publié à l['’]instant|aujourd['’]hui", re.IGNORECASE)


def parse_relative_date(text: str | None, scan_date: date) -> tuple[str | None, str | None]:
    """Date relative Indeed → (date ISO 'YYYY-MM-DD' ou None, précision ou None).

    - 'il y a N jours'  → scan_date − N, 'approx'
    - 'il y a 30+ jours' → scan_date − 30, 'floor30' (borne basse, exclue des axes temporels)
    - "Publié à l'instant" / "Aujourd'hui" → scan_date, 'approx'
    - sinon → (None, None) : on n'invente pas de date.
    """
    if not text:
        return None, None
    if _RE_FLOOR30.search(text):
        return (scan_date - timedelta(days=30)).isoformat(), "floor30"
    m = _RE_DAYS.search(text)
    if m:
        return (scan_date - timedelta(days=int(m.group(1)))).isoformat(), "approx"
    if _RE_TODAY.search(text):
        return scan_date.isoformat(), "approx"
    logger.debug("Date relative non reconnue: %r", text)
    return None, None
