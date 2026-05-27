import requests
from typing import List, Dict
from .config import AppConfig


class LLMClient:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.25, max_tokens: int = 1900) -> str:
        if self.cfg.llm_provider == "hf":
            return self._chat_hf(messages, temperature, max_tokens)
        if self.cfg.llm_provider == "local_openai":
            return self._chat_local_openai(messages, temperature, max_tokens)
        raise ValueError(f"Unknown LLM_PROVIDER: {self.cfg.llm_provider}")

    def _chat_hf(self, messages, temperature, max_tokens) -> str:
        if not self.cfg.hf_token:
            raise ValueError("HF_TOKEN is required for Hugging Face provider")

        headers = {
            "Authorization": f"Bearer {self.cfg.hf_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.hf_model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(self.cfg.hf_router_url, headers=headers, json=payload, timeout=180)
        if r.status_code >= 400:
            raise RuntimeError(f"Hugging Face API error {r.status_code}: {r.text}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return str(data)

    def _chat_local_openai(self, messages, temperature, max_tokens) -> str:
        url = self.cfg.local_openai_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.cfg.local_openai_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(url, json=payload, timeout=180)
        if r.status_code >= 400:
            raise RuntimeError(f"Local OpenAI-compatible API error {r.status_code}: {r.text}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return str(data)
