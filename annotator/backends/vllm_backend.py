"""Local vLLM backend for the full run on the submit-style GPU platform.

Weights live in S3 and are mounted into the job container through a SageMaker
input channel; the dev box never stores them. The channel directory is passed in
via the env var named by ReaderConfig.model_path_env.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List

from ..config import ReaderConfig
from .base import ChatRequest


class VllmBackend:
    def __init__(self, config: ReaderConfig) -> None:
        self.config = config
        self.model_path = config.resolve_model_path()
        self._llm = None

    def _ensure_loaded(self):
        if self._llm is None:
            from vllm import LLM

            self._llm = LLM(
                model=self.model_path,
                tensor_parallel_size=self.config.tensor_parallel_size,
                trust_remote_code=True,
                limit_mm_per_prompt={"image": 1},
                max_model_len=16384,
                gpu_memory_utilization=0.88,
                # Images are passed as file:// paths from the mounted data
                # channel; without this vLLM refuses them with
                # "Cannot load local files without --allowed-local-media-path".
                allowed_local_media_path=os.getenv("MEDIA_ROOT", "/opt/ml/input/data"),
            )
        return self._llm

    def generate(self, requests: List[ChatRequest], chunk: int = 64) -> Iterator[Dict[str, Any]]:
        """Run in chunks so results reach the JSONL (and the S3 checkpoint) as they
        finish; one llm.chat over everything would lose all progress on preemption."""
        if not requests:
            return
        from vllm import SamplingParams

        llm = self._ensure_loaded()
        # Qwen3.8 reasons before answering: on the first run 119/210 replies were
        # cut off mid-JSON at 2048 tokens (failed replies had a median length of
        # 8.5k chars vs 4.1k for successful ones). Give the reasoning room, and
        # ask for structured output so the JSON itself cannot be malformed.
        params = SamplingParams(
            temperature=self.config.temperature,
            max_tokens=int(os.getenv("READER_MAX_TOKENS", "8192")),
        )
        for start in range(0, len(requests), chunk):
            batch = requests[start : start + chunk]
            conversations = [
                [
                    {"role": "system", "content": item.system_prompt},
                    {"role": "user", "content": _content(item)},
                ]
                for item in batch
            ]
            # Qwen3.x honours this; models without it ignore the kwarg.
            outputs = llm.chat(
                conversations, params, use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            for item, output in zip(batch, outputs):
                yield {"uid": item.uid, "response": output.outputs[0].text}


def _content(request: ChatRequest) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    if request.image_path:
        content.append({"type": "image_url", "image_url": {"url": f"file://{request.image_path}"}})
    content.append({"type": "text", "text": request.prompt})
    return content
