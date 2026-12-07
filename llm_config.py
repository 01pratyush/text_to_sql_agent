"""LLM providers: what differs per provider lives here; the agent itself is shared.

Pick one with the LLM_PROVIDER environment variable (default: groq):

    $env:LLM_PROVIDER = "cerebras"; python -m evals run

To add a provider, add an entry to PROVIDERS. Provider-specific model settings
go in its model_kwargs.
"""

import os
import warnings
from dataclasses import dataclass, field

import groq
import openai
from langchain_cerebras import ChatCerebras
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from pydantic import BaseModel

# langchain_openai (under ChatCerebras) dumps the SDK's structured-output response,
# whose "parsed" field is typed None, so Pydantic warns on every call. The parsed
# output is unaffected
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)

DEFAULT_PROVIDER = "groq"


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    chat_class: type[BaseChatModel]
    model: str
    # Used for a call when model hits a rate limit. Leave as None to wait and
    # retry instead, which keeps every answer in a run from the same model
    fallback_model: str | None = None
    # Spaces out LLM calls on the client side; None means no throttling
    requests_per_min: float | None = None
    # What this provider's SDK raises on a rate limit (HTTP 429)
    rate_limit_errors: tuple[type[Exception], ...] = ()
    # Passed to chat_class as is: temperature and any provider-specific settings
    model_kwargs: dict = field(default_factory=dict)

    def describe(self) -> dict:
        """The settings as JSON-safe values, saved with each eval run."""
        return {
            "provider": self.name,
            "model": self.model,
            "fallback_model": self.fallback_model,
            "requests_per_min": self.requests_per_min,
            "model_kwargs": self.model_kwargs,
        }


PROVIDERS = {
    "groq": ProviderConfig(
        name="groq",
        chat_class=ChatGroq,
        model="openai/gpt-oss-120b",
        # Groq's rate limits are per model, so the smaller model is often still available
        fallback_model="openai/gpt-oss-20b",
        rate_limit_errors=(groq.RateLimitError,),
        model_kwargs={"temperature": 0},
    ),
    # Mostly for evals: a high daily token limit but few requests per minute.
    # No fallback, so a run's score comes from one model only
    "cerebras": ProviderConfig(
        name="cerebras",
        chat_class=ChatCerebras,
        model="gpt-oss-120b",
        # The limit is 5; slightly lower so calls can't land 6 in a rolling minute
        requests_per_min=4.5,
        # ChatCerebras is built on the OpenAI client, so it raises OpenAI's errors
        rate_limit_errors=(openai.RateLimitError,),
        model_kwargs={"temperature": 0},
    ),
}


def get_provider_config() -> ProviderConfig:
    """The provider selected by LLM_PROVIDER. Call after load_dotenv(), so .env can set it."""
    name = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise SystemExit(f"Unknown LLM_PROVIDER '{name}'. Choose from: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]


# One limiter per provider, shared by every model built for it: each node has
# its own model, but the provider's requests-per-minute limit is per account
_rate_limiters: dict[str, InMemoryRateLimiter] = {}


def _rate_limiter(config: ProviderConfig) -> InMemoryRateLimiter | None:
    if not config.requests_per_min:
        return None
    if config.name not in _rate_limiters:
        # max_bucket_size=1 prevents bursts: calls are evenly spaced, even after an idle period
        _rate_limiters[config.name] = InMemoryRateLimiter(
            requests_per_second=config.requests_per_min / 60,
            max_bucket_size=1,
        )
    return _rate_limiters[config.name]


def _make_chat_model(config: ProviderConfig, model: str, schema: type[BaseModel] | None):
    """A chat model whose reply must fit schema, or a plain one (text replies) if schema is None.

    json_schema with strict=True makes the provider enforce the schema. Without
    strict, Groq treats the schema as a hint, and gpt-oss-20b (the fallback) once
    replied with the schema itself. Function calling fails on Groq: gpt-oss
    sometimes answers in prose instead of calling the tool. include_raw=True
    returns {"raw", "parsed", "parsing_error"}, so output that still doesn't
    parse comes back as parsing_error, not an exception."""
    chat = config.chat_class(model=model, rate_limiter=_rate_limiter(config), **config.model_kwargs)
    if schema is None:
        return chat
    return chat.with_structured_output(schema, method="json_schema", strict=True, include_raw=True)


def build_llm(config: ProviderConfig, schema: type[BaseModel] | None = None):
    """The chat model for a node: with structured output if schema is given, plain otherwise.
    The fallback model is attached if the provider has one."""
    llm = _make_chat_model(config, config.model, schema)
    if config.fallback_model is None:
        return llm
    # Each call starts on model and switches only on a rate limit. Other errors
    # (bad request, auth) are raised, since another model wouldn't fix them
    return llm.with_fallbacks(
        [_make_chat_model(config, config.fallback_model, schema)],
        exceptions_to_handle=config.rate_limit_errors,
    )
