"""Temporal lifetime of the memory tokens, independent of trace history."""

import os


def get_trace_memory_mode():
    mode = os.environ.get("BRIDGEVLA_TRACE_MEMORY_MODE", "recurrent").strip().lower()
    if mode not in {"recurrent", "stage_only"}:
        raise ValueError(
            "BRIDGEVLA_TRACE_MEMORY_MODE must be recurrent or stage_only, "
            f"got {mode!r}"
        )
    return mode


def filter_trace_memory_cache(entry, mode):
    """Keep initial-scene references while excluding per-step memory state."""
    if mode != "stage_only":
        return entry
    if not isinstance(entry, dict):
        return None
    return {
        key: value
        for key, value in entry.items()
        if key not in {"state", "anchor_state", "initialized"}
    }
