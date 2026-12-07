from app.adapters.llm.base import LLMProvider
from app.adapters.llm.fallback_router import FallbackRouter
from app.config import Settings


def get_llm_provider(settings: Settings) -> LLMProvider:
    if settings.fallback_llm_provider == settings.llm_provider:
        raise ValueError("FALLBACK_LLM_PROVIDER must differ from LLM_PROVIDER")
    primary = _get_adapter(settings.llm_provider, settings)
    fallback = (
        _get_adapter(settings.fallback_llm_provider, settings)
        if settings.fallback_llm_provider is not None else None
    )
    return FallbackRouter(
        primary,
        fallback,
        fallback_model=settings.ollama_model if settings.fallback_llm_provider == "ollama" else None,
    )


def _get_adapter(provider: str, settings: Settings) -> LLMProvider:
    if provider == "mock":
        from app.adapters.llm.mock_llm import MockLLMProvider

        return MockLLMProvider(settings.mock_llm_latency_ms, settings.mock_llm_fail_times)
    if provider == "anthropic":
        from app.adapters.llm.anthropic_llm import AnthropicLLMProvider

        return AnthropicLLMProvider(
            settings.anthropic_api_key, settings.anthropic_model,
            max_tokens=settings.rate_limit_default_max_tokens,
        )
    if provider == "openai":
        from app.adapters.llm.openai_llm import OpenAILLMProvider

        return OpenAILLMProvider(
            settings.openai_api_key, settings.openai_llm_model, settings.openai_base_url,
            max_tokens=settings.rate_limit_default_max_tokens,
        )
    if provider == "ollama":
        from app.adapters.llm.ollama_llm import OllamaAdapter

        return OllamaAdapter(
            settings.ollama_base_url, settings.ollama_model,
            max_tokens=settings.rate_limit_default_max_tokens,
        )
    raise ValueError(f"Unknown LLM provider: {provider}")
