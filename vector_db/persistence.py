"""Save/load any index as a single JSON file.

The file holds vectors, ids, payloads and parameters, plus the index
structure itself: HNSW adjacency + levels + entry point, IVF centroids +
inverted lists.  Serializing the structure (rather than rebuilding) means a
round-trip preserves search results exactly, and loading is O(file size)
with no re-indexing.  Payloads must be JSON-serializable; ids must be ints
or strings (JSON object keys are not used, so int ids stay ints).
"""

from __future__ import annotations

import json
from pathlib import Path

from .exact import ExactIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex

_KINDS = {"exact": ExactIndex, "hnsw": HNSWIndex, "ivf": IVFIndex}
FORMAT_VERSION = 1


def save_index(index, path) -> Path:
    path = Path(path)
    state = index.to_dict()
    state["format_version"] = FORMAT_VERSION
    try:
        text = json.dumps(state)
    except TypeError as exc:
        raise TypeError(f"index is not JSON-serializable (check payloads/ids): {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_index(path):
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    kind = state.get("kind")
    if kind not in _KINDS:
        raise ValueError(f"unknown index kind {kind!r} in {path}")
    if state.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {state.get('format_version')!r}")
    return _KINDS[kind].from_dict(state)
