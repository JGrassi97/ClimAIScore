from typing import Dict, Any
from .base_client import BaseModelClient
from .openai_client import OpenAIClient
from .anthropic_client import AnthropicClient
from .gemini_client import GeminiClient
from .ollama_client import OllamaClient

class ModelFactory:
    @staticmethod
    def create_model(config: Dict[str, Any]) -> BaseModelClient:
        """Create model client based on configuration"""
        model_id = config["model_id"]
        max_tokens = config.get("max_tokens")
        print(f"Creating model client for {model_id} with max_tokens={max_tokens}")
        additional_params = config.get("additional_params", {})
        
        provider = config.get("provider")

        # Ollama: provider esplicito oppure prefisso ollama:
        if provider == "ollama" or model_id.startswith("ollama:") or model_id.startswith("ollama/"):
            # Supporta formati tipo ollama:llama3 / ollama/mistral / solo nome dopo prefisso
            clean_id = model_id.split(":", 1)[-1] if ":" in model_id else model_id
            clean_id = clean_id.split("/", 1)[-1] if "/" in clean_id else clean_id
            return OllamaClient(
                model_id=clean_id,
                max_tokens=max_tokens,
                **additional_params
            )

        if model_id.startswith("gpt-"):
            return OpenAIClient(
                model_id=model_id,
                max_tokens=max_tokens,
                **additional_params
            )
        elif model_id.startswith("claude-"):
            return AnthropicClient(
                model_id=model_id,
                max_tokens=max_tokens,
                **additional_params
            )
        elif model_id.startswith("gemini") or "gemini" in model_id.lower():
            return GeminiClient(
                model_id=model_id,
                max_tokens=max_tokens,
                **additional_params
            )
        else:
            raise ValueError(f"Unknown model id: {model_id}")
