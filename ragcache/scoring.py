"""Pure group-local ranking over an immutable usage snapshot."""
from __future__ import annotations

import math

WINDOW_SIZE = 200
KEEP_COUNT = 1
PAGE_KAPPA = 2.0
SCORE_EPSILON = 1e-12
KAPPA_MIN = 80.0
KAPPA_MAX = 160.0


def rank_group(ids, snapshot: dict, *, window_size: int | None = None, keep: int | None = None,
               page_kappa: float = PAGE_KAPPA) -> dict:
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
    if not math.isfinite(page_kappa) or page_kappa <= 0:
        raise ValueError("Invalid page_kappa")
    freq = scores
    scores, keys = {}, {}
    for i in ids:
        m = counts[i]["historical"] - 1
        utility = counts[i].get("page_utility_sum", 0.0)
        if utility is None or not math.isfinite(utility) or not 0 <= utility <= m:
            raise ValueError("Missing or invalid page utility")
        scores[i] = freq[i] * (1 + 0.2 * utility / (m + page_kappa))
        keys[i] = (m == 0, -utility / (m or 1), -counts[i]["recent"], i)
    # Anchor each tolerance cohort at its maximum to avoid non-transitive ties.
    order = sorted(ids, key=scores.get, reverse=True)
    ranked = []
    while len(ranked) < len(order):
        start = len(ranked)
        stop = start + 1
        while stop < len(order) and scores[order[start]] - scores[order[stop]] <= SCORE_EPSILON:
            stop += 1
        ranked.extend(sorted(order[start:stop], key=keys.get))
    return {"members": ids, "ranked": ranked, "retained": ranked[:keep],
            "scores": scores, "frequency": freq, "page_kappa": page_kappa, "p": p, "q": q, "D": divergence, "kappa": kappa,
            "recent_weight": weight, "mode": mode, "old_total": old, "recent_total": recent}
