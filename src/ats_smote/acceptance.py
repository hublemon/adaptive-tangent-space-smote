"""Acceptance rules C, M, S and Q as independent, vectorised predicates.

Every rule compares Euclidean distances through a relative threshold, so its
decision is unchanged by rigid motions and by uniform scaling of the data.

========  ==========================================================  =================
Rule      Accepts a candidate x~ generated from anchor x_i when        Rejection counter
========  ==========================================================  =================
Q clique  every pair of simplex vertices is within c * h_i            ``clique``
C         ||x~ - x_i|| <= rho * d_maj(x_i)                            ``radius``
S         d_min(x~) <= tau * h                                        ``support``
M         d_min(x~) < rho * d_maj(x~)                                 ``majority``
========  ==========================================================  =================

``d_min`` and ``d_maj`` are distances to the nearest training minority and
majority row. ``h`` is the median nearest-neighbour distance among training
minority rows and ``h_i`` the median distance from the anchor to its sampling
neighbours. Rules are evaluated in the table's order and a rejected candidate
is counted once, under the first rule it fails.

The rules only see training rows. They reduce intrusion into observed or
sparsely supported regions; they cannot certify the true class support.
"""

import numpy as np

RULES = ("contract", "majority", "support")
REJECTION_KEYS = ("clique", "radius", "support", "majority")


def parse_acceptance(acceptance):
    """Return the active subset of ``RULES`` in canonical order.

    ``acceptance`` is ``"none"``, one rule name, or a tuple/list of distinct
    rule names. Unknown names and duplicates raise ``ValueError``.
    """
    if isinstance(acceptance, str):
        names = () if acceptance == "none" else (acceptance,)
    elif isinstance(acceptance, (tuple, list)):
        names = tuple(acceptance)
    else:
        raise ValueError("acceptance must be 'none', a rule name, or a tuple of rule names.")
    for name in names:
        if not isinstance(name, str) or name not in RULES:
            raise ValueError(
                f"Unknown acceptance rule {name!r}; choose from {RULES} or pass 'none'."
            )
    if len(set(names)) != len(names):
        raise ValueError("acceptance must not repeat a rule.")
    return tuple(rule for rule in RULES if rule in names)


def support_scale(nearest_distance):
    """Scale ``h`` and the automatic ratio ``tau`` of the support rule.

    ``h`` is the median distance from each training minority row to its nearest
    other minority row and ``tau = q95 / median`` of the same distances, so
    about 95% of the observed rows would pass the rule against the remaining
    rows. Zero distances from exact duplicates are ignored when the median
    would otherwise be zero. Returns ``(0.0, 1.0)`` when no positive distance
    exists.
    """
    distance = np.asarray(nearest_distance, dtype=float)
    if not distance.size:
        return 0.0, 1.0
    if np.median(distance) <= 0:
        distance = distance[distance > 0]
        if not distance.size:
            return 0.0, 1.0
    scale = float(np.median(distance))
    return scale, float(np.quantile(distance, 0.95) / scale)


def clique_rule(longest_edge, anchor_scale, ratio):
    """Q: the selected simplex has no edge longer than ``ratio * anchor_scale``."""
    return np.asarray(longest_edge) <= ratio * np.asarray(anchor_scale)


def contract_rule(displacement_norm, anchor_majority_distance, ratio):
    """C: the candidate stays within ``ratio`` of the anchor's majority distance."""
    return np.asarray(displacement_norm) <= ratio * np.asarray(anchor_majority_distance)


def support_rule(minority_distance, scale, ratio):
    """S: the candidate is within ``ratio * scale`` of a training minority row."""
    return np.asarray(minority_distance) <= ratio * scale


def majority_rule(minority_distance, majority_distance, ratio):
    """M: the candidate is relatively closer to the minority than to the majority."""
    return np.asarray(minority_distance) < ratio * np.asarray(majority_distance)
