"""OpenAI-compatible backend, reusing api_sync's pooled streaming client."""
from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any, Dict, Iterator, List

from ..config import ReaderConfig
from .base import ChatRequest


def _image_data_url(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "jpeg"
    if suffix == "jpg":
        suffix = "jpeg"
    payload = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
    return f"data:image/{suffix};base64,{payload}"


def _build_content(request: ChatRequest) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    if request.image_path:
        content.append({"type": "image_url", "image_url": {"url": _image_data_url(request.image_path)}})
    content.append({"type": "text", "text": request.prompt})
    return content


class ApiBackend:
    def __init__(self, config: ReaderConfig) -> None:
        self.config = config
        self.api_keys = config.resolve_api_keys()
        base_url = config.resolve_base_url()
        if not base_url:
            # api_sync.QAWrapper silently falls back to Alibaba DashScope when no
            # base URL is set, which would send this key to the wrong provider.
            raise ValueError(
                f"reader '{config.name}': ${config.base_url_env} is unset; refusing to "
                "fall back to api_sync's default endpoint"
            )
        import os

        # QAWrapper reads MM_API_BASE_URL (not OPENAI_BASE_URL). Overwrite rather than
        # setdefault so a stale value from another reader cannot leak through.
        os.environ["MM_API_BASE_URL"] = base_url

    def generate(self, requests: List[ChatRequest]) -> Iterator[Dict[str, Any]]:
        if not requests:
            return
        yield from _run_async(self._generate_async(requests))

    async def _generate_async(self, requests: List[ChatRequest]):
        from api_sync.api import StreamGenerator

        system_prompt = requests[0].system_prompt
        generator = StreamGenerator(
            model_name=self.config.model,
            api_keys=self.api_keys,
            max_concurrent_per_key=self.config.max_concurrent_per_key,
            with_unique_id=True,
        )
        payload = [{"id": item.uid, "prompt": _build_content(item)} for item in requests]
        # With with_unique_id=True, api_sync yields {"id", "result"}. Requests that
        # exhaust their retries yield nothing; they stay absent from the output file,
        # so the next run picks them up again.
        async for result in generator.generate_stream(payload, system_prompt=system_prompt):
            if isinstance(result, dict):
                yield {"uid": str(result.get("id")), "response": result.get("result")}


def _run_async(agen) -> Iterator[Dict[str, Any]]:
    """Drive an async generator from sync code, yielding as results land."""
    loop = asyncio.new_event_loop()
    try:
        iterator = agen.__aiter__()
        while True:
            try:
                yield loop.run_until_complete(iterator.__anext__())
            except StopAsyncIteration:
                break
    finally:
        loop.close()
