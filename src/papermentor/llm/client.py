"""Chat-completion clients. One abstract interface, one OpenRouter implementation (any model family)."""
import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import requests

from papermentor import config
from papermentor.credentials import load_secret

RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass
class Completion:
    text: str
    model: str
    usage: dict = field(default_factory=dict)   # token counts and cost in USD, as reported by the provider


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, json_mode: bool = False, max_tokens: int = 800) -> Completion:
        ...


class OpenRouterClient(LLMClient):
    """Thread-safe (one HTTP session per thread) with retries on rate limits and server errors."""

    def __init__(self, model: str, reasoning: dict | None = None, max_retries: int = 4, timeout: int = 90):
        self.model = model
        self.reasoning = reasoning or {"enabled": False}   # short, well-specified tasks: no thinking by default
        self.max_retries = max_retries
        self.timeout = timeout
        self.api_key = load_secret("OPENROUTER_API_KEY")
        self.local = threading.local()

    @property
    def session(self) -> requests.Session:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["Authorization"] = f"Bearer {self.api_key}"
        return self.local.session

    def complete(self, system, user, json_mode=False, max_tokens=800):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "reasoning": self.reasoning,
            "usage": {"include": True},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(self.max_retries):
            try:
                response = self.session.post(config.OPENROUTER_URL, json=body, timeout=self.timeout)
                if response.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"status {response.status_code}")
                if not response.ok:   # a request error will not fix itself: fail with the provider's message
                    raise RuntimeError(f"{self.model}: HTTP {response.status_code}: {response.text[:300]}")
                data = response.json()
                text = data["choices"][0]["message"]["content"] or ""
                return Completion(text=text, model=data.get("model", self.model), usage=data.get("usage", {}))
            except (requests.RequestException, KeyError):
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt * 3)


def last_json_object(text: str) -> dict | None:
    """The last complete JSON object in a reply. Models occasionally write an answer, notice a mistake and
    write a corrected object after it; the last one is the corrected answer."""
    decoder, found = json.JSONDecoder(), None
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found = value
    return found
