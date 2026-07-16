from __future__ import annotations

import re
from typing import Any


class ContentFilter:
    """Sanitize generated text for notebook and export outputs."""

    def __init__(self) -> None:
        self._patterns = [
            (r"\s+", " "),
            (r"\n{3,}", "\n\n"),
        ]

    def sanitize(self, text: Any) -> str:
        if text is None:
            return ""
        value = str(text)
        value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
        for pattern, replacement in self._patterns:
            value = re.sub(pattern, replacement, value)
        return value.strip()
