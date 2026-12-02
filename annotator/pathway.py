"""Certify the GSH comprehension pathway from content properties, not reader guesses.

D = VAD distance between the literal emotion y_L and the conveyed emotion y*.
    Large D means a literal reading actively misleads -> sequential.
C = conventionality of the metaphor, from agreement between reader mappings
    (or agreement with a gold human mapping when one exists).
l = whether the literal scene stands alone, used to separate parallel from direct.

Thresholds delta_D and gamma_C are placeholders until calibrated on the ~200
manually audited samples; see onepage, Layer 2 / manual audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .taxonomy import distance

# PLACEHOLDER thresholds. Calibrate on the manual audit before the full run.
DELTA_D = 0.60
GAMMA_C = 0.65

DIRECT = "direct"
SEQUENTIAL = "sequential"
PARALLEL = "parallel"
NO_METAPHOR = "none"
UNCERTIFIED = "uncertified"


@dataclass
class PathwayResult:
    pathway: str
    deviation: Optional[float]
    conventionality: Optional[float]
    literal_trap: Optional[str]
    reason: str


def text_similarity(a: str, b: str) -> float:
    """Token-level Jaccard as a dependency-free stand-in.

    TODO: swap for sentence-embedding cosine before the full run; this is only
    good enough to exercise the pipeline during the pilot.
    """
    tokens_a = {token for token in _tokens(a)}
    tokens_b = {token for token in _tokens(b)}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _tokens(text: str) -> List[str]:
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in str(text).lower())
    return [token for token in cleaned.split() if len(token) > 2]


def mapping_agreement(
    mappings: Sequence[Dict[str, str]],
    gold: Optional[Dict[str, str]] = None,
) -> Optional[float]:
    """C: agreement with a gold mapping if available, else pairwise agreement."""

    def score(a: Dict[str, str], b: Dict[str, str]) -> float:
        target = text_similarity(a.get("target_domain", ""), b.get("target_domain", ""))
        source = text_similarity(a.get("source_domain", ""), b.get("source_domain", ""))
        return (target + source) / 2.0

    usable = [m for m in mappings if m.get("target_domain") or m.get("source_domain")]
    if gold and (gold.get("target_domain") or gold.get("source_domain")):
        if not usable:
            return None
        return sum(score(m, gold) for m in usable) / len(usable)
    if len(usable) < 2:
        return None
    pairs = [
        score(usable[i], usable[j])
        for i in range(len(usable))
        for j in range(i + 1, len(usable))
    ]
    return sum(pairs) / len(pairs) if pairs else None


def certify(
    literal_emotion: Optional[str],
    conveyed_emotion: str,
    is_metaphor: bool,
    mappings: Sequence[Dict[str, str]],
    scene_stands_alone: Optional[bool],
    gold_mapping: Optional[Dict[str, str]] = None,
    delta_d: float = DELTA_D,
    gamma_c: float = GAMMA_C,
) -> PathwayResult:
    if not is_metaphor:
        return PathwayResult(NO_METAPHOR, None, None, None, "annotated as literal")

    deviation: Optional[float] = None
    if literal_emotion and conveyed_emotion:
        try:
            deviation = distance(literal_emotion, conveyed_emotion)
        except KeyError:
            deviation = None

    conventionality = mapping_agreement(mappings, gold_mapping)

    if deviation is None:
        return PathwayResult(UNCERTIFIED, None, conventionality, literal_emotion, "no literal emotion")
    if deviation >= delta_d:
        return PathwayResult(
            SEQUENTIAL, deviation, conventionality, literal_emotion,
            f"D={deviation:.3f} >= delta_D={delta_d}",
        )
    if conventionality is None:
        return PathwayResult(UNCERTIFIED, deviation, None, literal_emotion, "no conventionality score")
    if conventionality >= gamma_c:
        return PathwayResult(
            DIRECT, deviation, conventionality, literal_emotion,
            f"D small, C={conventionality:.3f} >= gamma_C={gamma_c}",
        )
    if scene_stands_alone:
        return PathwayResult(
            PARALLEL, deviation, conventionality, literal_emotion,
            f"D small, C={conventionality:.3f} < gamma_C, literal scene stands alone",
        )
    return PathwayResult(
        UNCERTIFIED, deviation, conventionality, literal_emotion,
        "D small, C low, literal scene does not stand alone",
    )
