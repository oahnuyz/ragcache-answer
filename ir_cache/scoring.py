"""Pure group-local ranking over an immutable usage snapshot."""
from __future__ import annotations

import math

WINDOW_SIZE = 200
CHUNK_SIZE = 25
KEEP_COUNT = 2
KAPPA_MIN = 80.0
KAPPA_MAX = 160.0


def rank_group(ids, snapshot: dict, *, window_size: int | None = None, keep: int | None = None) -> dict:
    window_size = WINDOW_SIZE if window_size is None else window_size
    keep = KEEP_COUNT if keep is None else keep
    ids = sorted(set(ids))
    if not ids:
        raise ValueError("Cannot rank an empty semantic group")
    counts = snapshot["counts"]
    for i in ids:
        if i not in counts:
            raise ValueError("Missing usage initialization for entry: " + i)
        h, r = counts[i]["historical"], counts[i]["recent"]
        if type(h) is not int or type(r) is not int or not 0 <= r <= h or h < 1:
            raise ValueError("Invalid usage counters for entry: " + i)
    n = snapshot["n"]
    if type(n) is not int or not 0 <= n <= window_size:
        raise ValueError("Invalid frozen window length")
    old = sum(counts[i]["historical"] - counts[i]["recent"] for i in ids)
    recent = sum(counts[i]["recent"] for i in ids)
    if recent > n:
        raise ValueError("Group recent counts exceed the frozen window")
    p = {i: (counts[i]["historical"] - counts[i]["recent"]) / old for i in ids} if old else {}
    q = {i: counts[i]["recent"] / recent for i in ids} if recent else {}
    divergence = kappa = weight = None
    if old and recent:
        divergence = min(1.0, max(0.0, math.fsum(abs(p[i] - q[i]) for i in ids) / 2))
        kappa = KAPPA_MAX - (KAPPA_MAX - KAPPA_MIN) * divergence
        weight = n / (n + kappa)
        scores = {i: (1 - weight) * p[i] + weight * q[i] for i in ids}
        mode = "mixed"
    elif old:
        scores, mode = p, "history_only"
    elif recent:
        scores, mode = q, "recent_only"
    else:
        raise ValueError("Nonempty group has no admission or helpful-use records")
    ranked = sorted(ids, key=lambda i: (-scores[i], -counts[i]["recent"], i))
    return {"members": ids, "ranked": ranked, "retained": ranked[:keep],
            "scores": scores, "p": p, "q": q, "D": divergence, "kappa": kappa,
            "recent_weight": weight, "mode": mode, "old_total": old, "recent_total": recent}
