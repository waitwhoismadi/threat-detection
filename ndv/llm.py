from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from collections.abc import Callable
from typing import Any, Protocol

import requests

from ndv.config import PROJECT_ROOT

log = logging.getLogger(__name__)


class JsonLLM(Protocol):
    model: str

    def generate_json(
        self, system: str, prompt: str, cache_material: str,
        validate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any] | None: ...


class OllamaClient:
    def __init__(self, cfg: dict[str, Any], session: requests.Session | None = None) -> None:
        self.base_url: str = cfg["base_url"].rstrip("/")
        self.model: str = cfg["model"]
        self.temperature: float = float(cfg.get("temperature", 0))
        self.timeout: float = float(cfg.get("timeout_s", 120))
        self.retries: int = int(cfg.get("retries", 2))
        self.prompt_version: str = str(cfg.get("prompt_version", "v1"))
        cache_dir = Path(cfg.get("cache_dir", ".cache/llm"))
        self.cache_dir = cache_dir if cache_dir.is_absolute() else PROJECT_ROOT / cache_dir
        self.session = session or requests.Session()

    def available(self) -> tuple[bool, str]:
        try:
            resp = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            names = {m.get("name", "") for m in resp.json().get("models", [])}
        except (requests.RequestException, ValueError) as exc:
            return False, f"Ollama недоступна ({self.base_url}): {exc.__class__.__name__}"
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"модель {self.model} не скачана (ollama pull {self.model})"
        return True, "ok"

    def cache_key(self, cache_material: str) -> str:
        return hashlib.sha256(f"{self.model}\n{self.prompt_version}\n{cache_material}".encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        p = self._cache_path(key)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("Повреждённая запись кеша %s — игнорируется", p.name)
            return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path(key).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")

    def _request(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"temperature": self.temperature, "seed": 0},
        }
        resp = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def generate_json(
        self, system: str, prompt: str, cache_material: str,
        validate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any] | None:
        key = self.cache_key(cache_material)
        cached = self._cache_get(key)
        if cached is not None and (validate is None or validate(cached)):
            return cached
        last_err = ""
        for attempt in range(1 + self.retries):
            try:
                text = self._request(system, prompt)
                data = json.loads(text)
                if not isinstance(data, dict):
                    raise ValueError("ответ не является JSON-объектом")
                if validate is not None and not validate(data):
                    raise ValueError(f"неверная структура ответа: {text[:120]}")
            except (requests.RequestException, ValueError, KeyError) as exc:
                last_err = f"{exc.__class__.__name__}: {exc}"
                log.debug("LLM: попытка %d не удалась: %s", attempt + 1, last_err)
                continue
            self._cache_put(key, data)
            return data
        log.warning("LLM не дала корректный ответ после %d попыток: %s", 1 + self.retries, last_err[:200])
        return None
