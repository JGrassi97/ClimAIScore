import os
from typing import Dict, Any, Optional
#from google import genai
from .base_client import BaseModelClient

class GeminiClient(BaseModelClient):
    def __init__(self, model_id: str, max_tokens: Optional[int] = None, **kwargs):
        super().__init__(model_id, max_tokens, **kwargs)
        # Il client ottiene automaticamente la chiave da GEMINI_API_KEY
        #self.client = genai.Client()
    
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response using Gemini API"""
        try:
            # Prepara i parametri per la chiamata
            generation_params = {}
            
            # Unisci parametri aggiuntivi e kwargs
            all_params = {**self.additional_params, **kwargs}
            
            # Filtra parametri non supportati da Gemini
            for key, value in all_params.items():
                if key not in ['max_tokens'] and value is not None:
                    generation_params[key] = value
            
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                **generation_params
            )
            
            return response.text
            
        except Exception as e:
            raise Exception(f"Gemini API error: {str(e)}")
    
    def invoke(self, prompt: str, **kwargs):
        """LangChain-compatible invoke method"""
        try:
            text = self.generate_response(prompt, **kwargs)
            # Return object with .content attribute for compatibility
            class GeminiResponse:
                def __init__(self, content):
                    self.content = content
                    self.text = content
                def __str__(self):
                    return self.content
            
            return GeminiResponse(text)
        except Exception as e:
            raise Exception(f"Gemini invoke error: {str(e)}")
    
    def is_available(self) -> bool:
        """Check if Gemini API key is available"""
        return bool(os.getenv("GEMINI_API_KEY"))
