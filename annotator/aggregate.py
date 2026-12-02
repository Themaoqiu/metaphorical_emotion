"""Dawid-Skene aggregation of reader distributions into a soft hub label."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

from .taxonomy import HUB_LABELS


MIN_READERS_FOR_DS = 3


def dawid_skene(
    votes: Dict[str, Dict[str, Dict[str, float]]],
    n_iter: int = 30,
    smoothing: float = 0.5,
    tol: float = 1e-4,
    min_readers: int = MIN_READERS_FOR_DS,
) -> Dict[str, Dict[str, float]]:
    """EM estimate of true labels plus a confusion matrix per reader.

    votes: {uid: {reader_name: {label: prob}}}
    returns: {uid: {label: posterior}}

    Each reader's soft distribution is treated as fractional votes, so a reader
    that always says 'neutral' gets discounted rather than trusted.
    """
    uids = list(votes)
    if not uids:
        return {}
    readers = sorted({r for per_item in votes.values() for r in per_item})
    # With too few annotators the confusion matrices are unidentifiable: EM explains
    # the data by declaring one class the truth and every reader biased, collapsing
    # all predictions onto it. Measured on MET-Meme slice B with K=1: 7-class
    # accuracy 0.49 -> 0.14, with "happiness" predicted for nearly every item.
    if len(readers) < min_readers:
        raise ValueError(
            f"dawid_skene needs >= {min_readers} readers, got {len(readers)}: {readers}. "
            "Use average_votes() for fewer."
        )
    labels = list(HUB_LABELS)
    n_labels = len(labels)
    index = {label: i for i, label in enumerate(labels)}

    # Init posteriors with the plain average of the readers.
    posterior: Dict[str, List[float]] = {}
    for uid in uids:
        acc = [0.0] * n_labels
        for dist in votes[uid].values():
            for label, value in dist.items():
                if label in index:
                    acc[index[label]] += float(value)
        total = sum(acc) or 1.0
        posterior[uid] = [value / total for value in acc]

    prior = [1.0 / n_labels] * n_labels
    confusion: Dict[str, List[List[float]]] = {}

    for _ in range(n_iter):
        # M-step: class prior and per-reader confusion matrices.
        prior = [0.0] * n_labels
        for uid in uids:
            for i in range(n_labels):
                prior[i] += posterior[uid][i]
        total_prior = sum(prior) or 1.0
        prior = [value / total_prior for value in prior]

        confusion = {
            reader: [[smoothing] * n_labels for _ in range(n_labels)] for reader in readers
        }
        for uid in uids:
            for reader, dist in votes[uid].items():
                row = confusion[reader]
                for label, value in dist.items():
                    j = index.get(label)
                    if j is None:
                        continue
                    for i in range(n_labels):
                        row[i][j] += posterior[uid][i] * float(value)
        for reader in readers:
            for i in range(n_labels):
                row_total = sum(confusion[reader][i]) or 1.0
                confusion[reader][i] = [value / row_total for value in confusion[reader][i]]

        # E-step: posterior over true labels, in log space.
        delta = 0.0
        for uid in uids:
            logp = [math.log(max(prior[i], 1e-12)) for i in range(n_labels)]
            for reader, dist in votes[uid].items():
                row = confusion[reader]
                for label, value in dist.items():
                    j = index.get(label)
                    if j is None:
                        continue
                    weight = float(value)
                    for i in range(n_labels):
                        logp[i] += weight * math.log(max(row[i][j], 1e-12))
            peak = max(logp)
            exp_values = [math.exp(value - peak) for value in logp]
            total = sum(exp_values) or 1.0
            updated = [value / total for value in exp_values]
            delta = max(delta, max(abs(a - b) for a, b in zip(updated, posterior[uid])))
            posterior[uid] = updated
        if delta < tol:
            break

    return {uid: {labels[i]: posterior[uid][i] for i in range(n_labels)} for uid in uids}


def average_votes(dists: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Plain mean of reader distributions; the ablation baseline for Dawid-Skene."""
    acc: Dict[str, float] = {label: 0.0 for label in HUB_LABELS}
    for dist in dists:
        for label, value in dist.items():
            if label in acc:
                acc[label] += float(value)
    total = sum(acc.values()) or 1.0
    return {label: value / total for label, value in acc.items()}
