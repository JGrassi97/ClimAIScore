import json
import time
from typing import Optional, Dict, Any, List
import requests
from .base_client import BaseModelClient


class OllamaClient(BaseModelClient):
    """Client per modelli serviti da Ollama (istanza locale).

    Richiede un processo Ollama attivo (default: http://localhost:11434).
    Documentazione API: https://github.com/ollama/ollama
    """

    def __init__(
        self,
        model_id: str,
        max_tokens: Optional[int] = None,
        host: str = "http://localhost:11434",
        temperature: float = 0.7,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        **kwargs: Any,
    ):
        super().__init__(model_id, max_tokens, **kwargs)
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        # Parametri extra salvati in self.additional_params dal base __init__

    # ------------------------------- Helper HTTP ---------------------------- #
    def _post(self, path: str, payload: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
        url = f"{self.host}{path}"
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    # ------------------------------ API Methods ----------------------------- #
    def generate_response(self, prompt: str, system: Optional[str] = None, **kwargs) -> str:
        """Genera testo usando /api/generate (single turn, no streaming)."""
        options: Dict[str, Any] = {
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            options["top_p"] = self.top_p
        if self.repeat_penalty is not None:
            options["repeat_penalty"] = self.repeat_penalty
        if self.max_tokens is not None:
            # Ollama usa num_predict per limitare i token
            options["num_predict"] = self.max_tokens

        # Merge con eventuali kwargs (solo chiavi note vengono propagate)
        for k in ["temperature", "top_p", "repeat_penalty", "num_predict"]:
            if k in kwargs and kwargs[k] is not None:
                # num_predict alias di max_tokens lato utente
                if k == "num_predict":
                    options["num_predict"] = kwargs[k]
                else:
                    options[k] = kwargs[k]

        payload = {
            "model": self.model_id,
            "prompt": prompt if system is None else f"System: {system}\n\nUser: {prompt}",
            "options": options,
            "stream": False,
        }

        data = self._post("/api/generate", payload)
        return data.get("response", "")

    def invoke(self, prompt: str, **kwargs):  # compatibilità LangChain-like
        text = self.generate_response(prompt, **kwargs)

        class OllamaResponse:
            def __init__(self, content: str):
                self.content = content
                self.text = content

            def __str__(self):
                return self.content

        return OllamaResponse(text)

    def generate_chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat multi-turn usando /api/chat.

        messages: lista di dizionari con chiavi 'role' (system|user|assistant) e 'content'.
        """
        options: Dict[str, Any] = {"temperature": self.temperature}
        if self.top_p is not None:
            options["top_p"] = self.top_p
        if self.repeat_penalty is not None:
            options["repeat_penalty"] = self.repeat_penalty
        if self.max_tokens is not None:
            options["num_predict"] = self.max_tokens

        payload = {
            "model": self.model_id,
            "messages": messages,
            "options": options,
            "stream": False,
        }
        data = self._post("/api/chat", payload)
        # Risposta finale in message.content
        return data.get("message", {}).get("content", "")

    def embed(self, text: str) -> List[float]:
        """Ottiene embedding (se supportato dal modello) via /api/embeddings."""
        payload = {"model": self.model_id, "prompt": text}
        data = self._post("/api/embeddings", payload, timeout=120)
        return data.get("embedding", [])

    def is_available(self) -> bool:
        """Controlla se il server Ollama risponde."""
        try:
            url = f"{self.host}/api/tags"
            resp = requests.get(url, timeout=3)
            return resp.status_code == 200
        except Exception:
            return False
