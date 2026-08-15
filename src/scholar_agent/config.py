"""Central configuration via pydantic-settings.

Every knob of ScholarAgent is configurable through environment variables or a
`.env` file at the repository root. See `.env.example` for the documented set.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _env_file() -> Path:
    """Locate `.env`: prefer a local `.env` that actually defines our keys,
    otherwise fall back to the repository root so the app works when launched
    from an unrelated working directory."""
    local = Path(".env")
    if local.exists() and "LLM_API_KEY" in local.read_text(encoding="utf-8", errors="ignore"):
        return local
    return Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM backend (any OpenAI-compatible endpoint) ----
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 16384
    llm_max_retries: int = 3
    llm_retry_delay: float = 3.0
    llm_max_concurrency: int = 4
    # Reasoning models (deepseek-v4 family) may exhaust the token budget on
    # reasoning and return empty content; disable thinking by default.
    llm_disable_thinking: bool = True

    # ---- Embedding / retrieval ----
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    retriever_strategy: str = "mmr"  # dense | mmr | hybrid
    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_k: int = 3
    retrieval_fetch_k: int = 10
    retrieval_lambda_mult: float = 0.7

    # ---- Document parsing ----
    parser_backend: str = "auto"  # auto | mineru | pypdf
    noise_threshold_px: int = 100

    # ---- LaTeX compilation ----
    latex_engine: str = "xelatex"
    compile_timeout: int = 60
    max_compile_revisions: int = 3

    # ---- Agent guardrails ----
    agent_recursion_limit: int = 25
    agent_budget_max_calls: int = 40
    reviewer_max_rounds: int = 2

    # ---- Runtime paths (relative to the working directory) ----
    data_dir: Path = Path("data")
    workspace_dir: Path = Path("workspace")

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
