import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def _json_default(o: Any):
    """Default JSON serializer for non-standard types."""
    if isinstance(o, Path):
        return str(o)
    return str(o)


def dump_json(path: Path, obj: Any) -> None:
    """Dump object to JSON file with pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
