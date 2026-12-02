"""Layered, resumable annotation pipeline.

Layer 0  dedup (source fields, then pHash)
Layer 1  text-blind filter
Layer 2  merged reader annotation (API or vLLM backend)
Layer 3  Dawid-Skene aggregation + GSH pathway certification
Layer 4  trace generation + hindsight check
Layer 5  balancing and splits
"""
