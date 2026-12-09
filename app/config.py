"""Runtime settings, read from environment variables (and .env for local use)."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    artifacts_dir: Path = BASE_DIR / "artifacts"
    frontend_dir: Path = BASE_DIR / "frontend"
    serve_frontend: bool = True
    log_level: str = "INFO"
    cors_origins: str = ""                 # comma separated; empty = same origin only
    rate_limit_per_minute: int = 120       # per client IP, 0 disables
    trusted_proxy_hops: int = 0            # proxies in front that append X-Forwarded-For
    default_limit: int = 10
    default_min_score: float = 0.01
    semantic_weight: float = Field(0.6, ge=0, le=1)           # 0 = TF-IDF only, 1 = embeddings only
    tmdb_api_key: SecretStr = SecretStr("")  # v3 key or v4 read access token
    tmdb_timeout: float = 4.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
