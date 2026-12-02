"""Read-only probe of the E2B-compatible sandbox platform. Creates nothing.

Prints only sandbox ids and metadata (never tokens or env).
"""
import sys

sys.path.insert(0, ".")
from annotator.config import load_dotenv  # noqa: E402

load_dotenv(".secrets/e2b.env")

from e2b import Sandbox  # noqa: E402

pager = Sandbox.list(limit=100, request_timeout=30)
total = 0
while True:
    items = pager.next_items()
    if not items:
        break
    for item in items:
        total += 1
        meta = item.metadata or {}
        print(item.sandbox_id, getattr(item, "state", ""), {k: meta.get(k) for k in ("purpose", "batch", "repository", "project")})
    if not pager.has_next:
        break
print("sandboxes visible:", total)
