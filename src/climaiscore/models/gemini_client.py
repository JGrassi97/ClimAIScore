import os
import logging
from typing import Dict, Any, Optional
#from google import genai
from .base_client import BaseModelClient

logger = logging.getLogger(__name__)

class GeminiClient(BaseModelClient):
    def __init__(self, model_id: str, max_tokens: Optional[int] = None, **kwargs):
        super().__init__(model_id, max_tokens, **kwargs)
        
        # Verificare che l'API key sia presente
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        
        logger.info(f"Initializing Gemini client with model: {model_id}")
        
        try:
            # Il client ottiene automaticamente la chiave da GEMINI_API_KEY
            #self.client = genai.Client()
            logger.info(f"Gemini client initialized successfully for model: {model_id}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise
    
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response using Gemini API"""
        try:
            logger.debug(f"Generating response with Gemini model: {self.model_id}")
            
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
            
            logger.debug(f"Gemini response generated successfully, length: {len(response.text)}")
            return response.text
            
        except Exception as e:
            logger.error(f"Gemini API error for model {self.model_id}: {str(e)}")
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
            logger.error(f"Gemini invoke error: {str(e)}")
            raise Exception(f"Gemini invoke error: {str(e)}")
    
    def is_available(self) -> bool:
        """Check if Gemini API key is available"""
        return bool(os.getenv("GEMINI_API_KEY"))
