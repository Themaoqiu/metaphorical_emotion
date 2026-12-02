"""Reader/annotation config. API credentials come from .env, never from the repo."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (no dependency); existing env vars win."""
    path = Path(path)
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass
class ReaderConfig:
    """One annotation reader.

    backend='api'   -> OpenAI-compatible endpoint (base_url + api_key from env)
    backend='vllm'  -> local vLLM, weights mounted from the S3 input channel
    """

    name: str
    model: str
    backend: str = "api"
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    # vLLM-only: path inside the container, populated by the SageMaker input channel.
    model_path_env: Optional[str] = None
    tensor_parallel_size: int = int(os.getenv("READER_TP", "4"))
    max_concurrent_per_key: int = 32
    temperature: float = 0.6
    extra: Dict[str, str] = field(default_factory=dict)

    def resolve_api_keys(self) -> List[str]:
        raw = os.getenv(self.api_key_env, "")
        keys = [item.strip() for item in raw.split(",") if item.strip()]
        if not keys:
            raise ValueError(
                f"reader '{self.name}': no API key found in ${self.api_key_env}. "
                "Set it in .env (never commit it)."
            )
        return keys

    def resolve_base_url(self) -> Optional[str]:
        return os.getenv(self.base_url_env) or None

    def resolve_model_path(self) -> str:
        """Container-local weights dir for vLLM; weights live in S3, not on the dev box."""
        if not self.model_path_env:
            raise ValueError(f"reader '{self.name}': model_path_env is required for vllm backend")
        path = os.getenv(self.model_path_env)
        if not path:
            raise ValueError(
                f"reader '{self.name}': ${self.model_path_env} is unset. "
                "It should point at the mounted input channel inside the job container."
            )
        return path


# The two open-weight readers have no public API, so they always run as submitted
# vLLM jobs with weights mounted from S3. Only the third reader is API-based.
DEFAULT_READERS: List[ReaderConfig] = [
    ReaderConfig(
        name="qwen",
        model="Qwen/Qwen3.8-Flash-Next",
        backend="vllm",
        model_path_env="QWEN_MODEL_DIR",
    ),
    ReaderConfig(
        name="internvl",
        model="OpenGVLab/InternVL3_5-38B",
        backend="vllm",
        model_path_env="INTERNVL_MODEL_DIR",
    ),
    ReaderConfig(
        name="gpt",
        model=os.getenv("GPT_MODEL", "gpt-6.1-terra"),
        backend="api",
        base_url_env="GPT_BASE_URL",
        api_key_env="GPT_API_KEY",
    ),
]


# Layer 4 trace generation: highest-quality step, since SFT copies these traces
# verbatim. Image-conditioned, unlike v1's text-only rationalisation.
TRACE_WRITER = ReaderConfig(
    name="trace_writer",
    model=os.getenv("TRACE_MODEL", "gpt-6.1-terra"),
    backend="api",
    base_url_env="GPT_BASE_URL",
    api_key_env="GPT_API_KEY",
)


@dataclass
class PipelineConfig:
    work_dir: Path = Path("output/annotate")
    readers: List[ReaderConfig] = field(default_factory=lambda: list(DEFAULT_READERS))
    # Layer 1 text-blind filter: drop items answerable from OCR text alone.
    blind_trials: int = 8
    blind_threshold: float = 0.5
    # Layer 3: drop ambiguous aggregated labels.
    max_label_entropy: float = 1.2
    # Layer 4: regeneration budget for the hindsight check.
    max_trace_retries: int = 3
    trace_writer: ReaderConfig = field(default_factory=lambda: TRACE_WRITER)

    def layer_path(self, name: str) -> Path:
        return self.work_dir / f"{name}.jsonl"
