"""Reader backends. Same prompt + parsing on both sides; only transport differs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Protocol

from ..config import ReaderConfig


@dataclass
class ChatRequest:
    uid: str
    prompt: str
    image_path: Optional[str] = None
    system_prompt: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


class ReaderBackend(Protocol):
    """Yields {'uid': ..., 'response': ...} as results arrive, so progress survives preemption."""

    def generate(self, requests: List[ChatRequest]) -> Iterator[Dict[str, Any]]: ...


def build_backend(config: ReaderConfig) -> ReaderBackend:
    if config.backend == "api":
        from .api_backend import ApiBackend

        return ApiBackend(config)
    if config.backend == "vllm":
        from .vllm_backend import VllmBackend

        return VllmBackend(config)
    raise ValueError(f"unknown backend '{config.backend}' for reader '{config.name}'")
