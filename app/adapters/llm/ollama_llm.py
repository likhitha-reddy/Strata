from app.adapters.llm.openai_llm import OpenAILLMProvider


class OllamaAdapter(OpenAILLMProvider):
    """Use Ollama's local OpenAI-compatible API without an external API key."""

    provider_name = "ollama"

    def __init__(
        self, base_url: str = "http://127.0.0.1:11434", model: str = "llama3.2",
        max_tokens: int = 1024,
    ) -> None:
        url = base_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        super().__init__(api_key="ollama", model=model, base_url=url, max_tokens=max_tokens)
