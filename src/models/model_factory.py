from typing import Dict, Any
from .base_client import BaseModelClient
from .openai_client import OpenAIClient
from .anthropic_client import AnthropicClient
from .gemini_client import GeminiClient

class ModelFactory:
    @staticmethod
    def create_model(config: Dict[str, Any]) -> BaseModelClient:
        """Create model client based on configuration"""
        model_id = config["model_id"]
        max_tokens = config.get("max_tokens")
        print(f"Creating model client for {model_id} with max_tokens={max_tokens}")
        additional_params = config.get("additional_params", {})
        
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
        elif model_id.startswith("gemini"):
            return GeminiClient(
                model_id=model_id,
                max_tokens=max_tokens,
                **additional_params
            )
        else:
            raise ValueError(f"Unknown model id: {model_id}")