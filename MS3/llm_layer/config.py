"""Model list and API keys. Keys are NEVER stored in the repository: they come from environment variables, optionally loaded
from an uncommitted `.env` file (copy `.env.example` to `.env` and fill it in)."""
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict

# base URL and the environment variable that holds the key, per provider (all of them speak the OpenAI chat-completions format)
PROVIDER_DEFAULTS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
    "huggingface": {"base_url": "https://router.huggingface.co/v1", "api_key_env": "HF_TOKEN"},
    "ollama": {"base_url": "http://localhost:11434/v1", "api_key_env": ""},        # local model, no key needed
    "mock": {"base_url": "", "api_key_env": ""},                                   # offline test double (llm_layer/mock_models.py)
}


@dataclass
class ModelSpec:
    id: str                          # the name used everywhere in the app and in the report, e.g. "groq/llama-8b"
    provider: str                    # key of PROVIDER_DEFAULTS
    model: str                       # the provider's own model name
    label: str = ""                  # friendly name for the interface
    family: str = ""                 # e.g. "Llama" (the milestone asks to mix families and sizes)
    size: str = ""                   # e.g. "8B"
    api_key_env: str = ""
    base_url: str = ""
    supports_system_role: bool = True
    temperature: float = 0.0         # 0 = repeatable answers, needed for a fair comparison
    max_tokens: int = 400
    timeout_s: float = 60.0
    optional: bool = False           # optional models (e.g. a local Ollama one) are NOT used by the evaluation unless you ask for them with --model-ids
    min_interval_s: float = 0.0      # pause between calls to the same model (free tiers have per-minute limits)

    def __post_init__(self):
        defaults = PROVIDER_DEFAULTS.get(self.provider)
        if defaults is None:
            raise ValueError(f"unknown provider '{self.provider}' for model '{self.id}' (known: {', '.join(PROVIDER_DEFAULTS)})")
        self.base_url = self.base_url or defaults["base_url"]
        self.api_key_env = self.api_key_env or defaults["api_key_env"]

    @property
    def display(self) -> str:
        return self.label or self.id

    @property
    def key_present(self) -> bool:
        return (not self.api_key_env) or bool(os.environ.get(self.api_key_env, "").strip())


def load_dotenv(path: str = ".env", override: bool = False) -> None:
    """Tiny .env reader (KEY=value lines). Real environment variables win unless override=True."""
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


def load_models(path) -> Dict[str, ModelSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    allowed = {f.name for f in fields(ModelSpec)}
    specs: Dict[str, ModelSpec] = {}
    for entry in data["models"]:
        spec = ModelSpec(**{k: v for k, v in {**defaults, **entry}.items() if k in allowed})
        if spec.id in specs:
            raise ValueError(f"duplicate model id '{spec.id}' in {path}")
        specs[spec.id] = spec
    return specs
