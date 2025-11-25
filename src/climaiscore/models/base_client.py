"""
Base client class for LLM models.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class BaseModelClient(ABC):
    """Base class for all model clients."""
    
    def __init__(self, model_id: str, max_tokens: Optional[int] = None, **kwargs):
        """
        Initialize the model client.
        
        Args:
            model_id: Model identifier
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
        """
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.additional_params = kwargs
    
    @abstractmethod
    def generate_response(self, prompt: str, **kwargs) -> str:
        """
        Generate response from the model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional generation parameters
            
        Returns:
            Generated response text
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the model is available.
        
        Returns:
            True if model is available, False otherwise
        """
        pass
    
    def invoke(self, prompt: str, **kwargs):
        """
        LangChain-compatible invoke method.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
            
        Returns:
            Response object with .content attribute
        """
        text = self.generate_response(prompt, **kwargs)
        
        class ModelResponse:
            def __init__(self, content):
                self.content = content
                self.text = content
            
            def __str__(self):
                return self.content
        
        return ModelResponse(text)
