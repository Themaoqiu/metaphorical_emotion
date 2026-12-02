"""Hub label set, VAD coordinates, and projection to each benchmark taxonomy.

Hub H = Plutchik-8 + love + neutral (matches EmoMeta's 10 classes).
VAD values are placeholders to be replaced by an NRC-VAD v2 lookup; every
coordinate here is marked so it is obvious they are not yet the real lexicon.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

HUB_LABELS: Tuple[str, ...] = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
    "love",
    "neutral",
)

# PLACEHOLDER coordinates (valence, arousal, dominance) in [-1, 1].
# TODO: replace with NRC-VAD v2 lookup before the pilot is annotated.
VAD_PLACEHOLDER: Dict[str, Tuple[float, float, float]] = {
    "joy": (0.80, 0.55, 0.55),
    "trust": (0.60, 0.15, 0.40),
    "fear": (-0.65, 0.70, -0.55),
    "surprise": (0.10, 0.75, -0.10),
    "sadness": (-0.70, -0.30, -0.45),
    "disgust": (-0.65, 0.30, 0.05),
    "anger": (-0.60, 0.70, 0.35),
    "anticipation": (0.35, 0.45, 0.25),
    "love": (0.85, 0.45, 0.40),
    "neutral": (0.00, -0.10, 0.00),
    # Benchmark-specific words that are not hub labels.
    "happiness": (0.80, 0.55, 0.55),
    "sorrow": (-0.70, -0.30, -0.45),
    "hate": (-0.70, 0.55, 0.20),
    "positive": (0.70, 0.35, 0.40),
    "negative": (-0.65, 0.40, -0.10),
    "amusement": (0.75, 0.50, 0.40),
    "awe": (0.30, 0.65, -0.25),
    "contentment": (0.70, -0.20, 0.40),
    "excitement": (0.70, 0.80, 0.50),
    "very positive": (0.90, 0.60, 0.55),
}

# Benchmark taxonomies, by name.
TAXONOMIES: Dict[str, Tuple[str, ...]] = {
    "hub10": HUB_LABELS,
    "metmeme7": ("happiness", "love", "anger", "sorrow", "fear", "hate", "surprise"),
    "polarity3": ("positive", "neutral", "negative"),
    "mikels8": (
        "amusement",
        "awe",
        "contentment",
        "excitement",
        "anger",
        "disgust",
        "fear",
        "sadness",
    ),
    "ekman7": ("joy", "anger", "disgust", "fear", "sadness", "surprise", "neutral"),
    "valence5": ("very negative", "negative", "neutral", "positive", "very positive"),
}

# Taxonomies the model may see during training. mikels8 / ekman7 are held out so
# EmoSet / EEmo-Bench test an unseen label system (onepage, Benchmark notes).
TRAIN_TAXONOMIES: Tuple[str, ...] = ("hub10", "metmeme7", "polarity3", "valence5")
HELDOUT_TAXONOMIES: Tuple[str, ...] = ("mikels8", "ekman7")

# Plutchik dyads: a hub label that is really a blend of two others.
# 'hate' has no Plutchik counterpart; mapping it to disgust+anger is OUR choice
# and must be stated in the paper.
STRUCTURAL_PRIOR: Dict[str, Tuple[str, ...]] = {
    "love": ("joy", "trust"),
    "awe": ("fear", "surprise"),
    "hate": ("disgust", "anger"),
}


def vad(label: str) -> Tuple[float, float, float]:
    key = label.strip().lower()
    if key not in VAD_PLACEHOLDER:
        raise KeyError(f"no VAD entry for '{label}'")
    return VAD_PLACEHOLDER[key]


def distance(a: str, b: str) -> float:
    """Euclidean distance in VAD space; the basis of D and of the distance reward."""
    va, vb = vad(a), vad(b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))


def max_distance(labels: Sequence[str]) -> float:
    best = 0.0
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            best = max(best, distance(a, b))
    return best or 1.0


# Exact cross-taxonomy synonyms. A hub label with a synonym in the target maps
# one-to-one; VAD is only a fallback for labels with no counterpart. Softmax over
# every label let a dominant label's mass split across VAD-adjacent targets
# (joy -> happiness + love) and lose the argmax to a weaker, concentrated one.
SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "joy": ("joy", "happiness", "amusement"),
    "sadness": ("sadness", "sorrow"),
    "disgust": ("disgust", "hate"),
    "anger": ("anger",),
    "fear": ("fear",),
    "surprise": ("surprise",),
    "love": ("love",),
    "trust": ("trust",),
    "anticipation": ("anticipation",),
    "neutral": ("neutral",),
}

# Polarity is a valence cut, not a nearest-neighbour lookup (onepage, section 1).
POLARITY_BAND = 0.2


def _polarity(label: str) -> str:
    valence = vad(label)[0]
    if valence > POLARITY_BAND:
        return "positive"
    if valence < -POLARITY_BAND:
        return "negative"
    return "neutral"


def _valence5(label: str) -> str:
    """5-level valence cut (MultiMET scale). Strong poles need |v| >= 0.75."""
    valence = vad(label)[0]
    if valence >= 0.75:
        return "very positive"
    if valence > POLARITY_BAND:
        return "positive"
    if valence <= -0.75:
        return "very negative"
    if valence < -POLARITY_BAND:
        return "negative"
    return "neutral"


def projection_matrix(target: Sequence[str], tau: float = 0.25) -> Dict[str, Dict[str, float]]:
    """Row-stochastic M mapping each hub label onto a target taxonomy.

    Priority per hub label: polarity cut (3-class targets) > exact synonym >
    Plutchik dyad components present in the target > VAD softmax fallback.
    """
    target = tuple(target)
    is_polarity = set(target) == {"positive", "neutral", "negative"}
    is_valence5 = set(target) == set(TAXONOMIES["valence5"])
    matrix: Dict[str, Dict[str, float]] = {}
    for hub in HUB_LABELS:
        row = {label: 0.0 for label in target}
        if is_polarity:
            row[_polarity(hub)] = 1.0
            matrix[hub] = row
            continue
        if is_valence5:
            row[_valence5(hub)] = 1.0
            matrix[hub] = row
            continue
        synonym = next((s for s in SYNONYMS.get(hub, ()) if s in row), None)
        if synonym:
            row[synonym] = 1.0
            matrix[hub] = row
            continue
        components = [c for c in STRUCTURAL_PRIOR.get(hub, ()) if c in row]
        if components:
            for c in components:
                row[c] = 1.0 / len(components)
            matrix[hub] = row
            continue
        weights = {label: math.exp(-(distance(hub, label) ** 2) / tau) for label in target}
        total = sum(weights.values()) or 1.0
        matrix[hub] = {label: value / total for label, value in weights.items()}
    return matrix


def project(hub_dist: Dict[str, float], taxonomy: str, tau: float = 0.25) -> Dict[str, float]:
    """Push a hub-space distribution q through M onto a benchmark taxonomy."""
    target = TAXONOMIES[taxonomy]
    matrix = projection_matrix(target, tau=tau)
    out = {label: 0.0 for label in target}
    for hub, mass in hub_dist.items():
        row = matrix.get(hub.strip().lower())
        if not row:
            continue
        for label, weight in row.items():
            out[label] += mass * weight
    total = sum(out.values()) or 1.0
    return {label: value / total for label, value in out.items()}


def argmax_label(dist: Dict[str, float]) -> str:
    return max(dist.items(), key=lambda kv: kv[1])[0]


def entropy(dist: Dict[str, float]) -> float:
    total = sum(dist.values()) or 1.0
    out = 0.0
    for value in dist.values():
        p = value / total
        if p > 0:
            out -= p * math.log(p)
    return out


def normalize_label(text: str) -> str:
    """Lowercase + strip; lets 'Joy.' and 'joy' compare equal."""
    return " ".join("".join(ch if ch.isalpha() or ch.isspace() else " " for ch in text).lower().split())


def sample_taxonomy(rng, hub_label: str, subset_prob: float = 0.3) -> Tuple[str, Tuple[str, ...]]:
    """Draw a training-time label set for one sample (onepage, section 1).

    Returns (taxonomy_name, shuffled option list). With probability subset_prob the
    option list is a random subset of a fine-grained taxonomy that still contains
    the projected gold label, so the model cannot rely on a fixed option count.
    """
    name = rng.choice(TRAIN_TAXONOMIES)
    options = list(TAXONOMIES[name])
    if name in ("hub10", "metmeme7") and rng.random() < subset_prob:
        gold = argmax_label(project({hub_label: 1.0}, name))
        others = [o for o in options if o != gold]
        k = rng.randint(max(2, len(options) // 2), len(options) - 1)
        options = [gold] + rng.sample(others, k - 1)
        name = f"{name}_subset"
    rng.shuffle(options)
    return name, tuple(options)


def gold_in(options: Sequence[str], hub_dist: Dict[str, float], taxonomy: str) -> str:
    """Gold answer for a given option list: project q onto the base taxonomy, then
    take the best-scoring label that is actually offered."""
    base = taxonomy.replace("_subset", "")
    projected = project(hub_dist, base)
    offered = {label: projected.get(label, 0.0) for label in options}
    return argmax_label(offered)
