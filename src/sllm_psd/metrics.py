from __future__ import annotations

import re
from typing import Any


DETAIL_RE = re.compile(
    r"tokens=(?P<tokens>\d+)\s+wall=(?P<wall>[\d.]+)s\s+"
    r"POOLED=(?P<tput>[\d.]+)\s+tok/s(?:\s+AL=(?P<al>[\d.]+))?"
)


def parse_xpress_stdout(text: str) -> dict[str, Any]:
    matches = list(DETAIL_RE.finditer(text))
    if not matches:
        return {}
    match = matches[-1]
    result: dict[str, Any] = {
        "generated_tokens": int(match.group("tokens")),
        "wall_seconds": float(match.group("wall")),
        "tokens_per_second": float(match.group("tput")),
    }
    if match.group("al") is not None:
        result["acceptance_length"] = float(match.group("al"))
    return result
