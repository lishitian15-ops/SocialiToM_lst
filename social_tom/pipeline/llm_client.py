"""
Minimal OpenAI-compatible LLM client for SocialiToM story infilling.

The client reads configuration from environment variables:
  OPENAI_API_KEY
  OPENAI_BASE_URL
  OPENAI_MODEL

It uses the OpenAI Python SDK when available, and falls back to the standard
library so the examples can run without installing extra packages first.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional


def load_env(path: Optional[str | Path] = None, override: bool = False) -> Optional[Path]:
    """Load simple KEY=VALUE lines from a .env file.

    If path is not provided, search upward from the current working directory.
    This intentionally supports only straightforward .env syntax and does not
    echo secret values.
    """
    env_path = Path(path).expanduser().resolve() if path else _find_env_file()
    if env_path is None or not env_path.exists():
        return None

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value
    return env_path


def _find_env_file() -> Optional[Path]:
    start = Path.cwd().resolve()
    for directory in [start, *start.parents]:
        candidate = directory / ".env"
        if candidate.exists():
            return candidate
    return None


class OpenAICompatibleLLM:
    """Small adapter exposing generate(prompt), as expected by SocialStoryInfiller."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 700,
        timeout: int = 120,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required.")
        if not base_url:
            raise ValueError("OPENAI_BASE_URL is required.")
        if not model:
            raise ValueError("OPENAI_MODEL is required.")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @classmethod
    def from_env(cls, **kwargs) -> "OpenAICompatibleLLM":
        return cls(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", ""),
            model=os.environ.get("OPENAI_MODEL", ""),
            **kwargs,
        )

    @classmethod
    def from_named_env(
        cls,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        base_url_env: str = "OPENAI_BASE_URL",
        model_env: str = "OPENAI_MODEL",
        model_default: str = "",
        allow_empty_api_key: bool = False,
        api_key_default: str = "EMPTY",
        **kwargs,
    ) -> "OpenAICompatibleLLM":
        api_key = os.environ.get(api_key_env, "")
        base_url = os.environ.get(base_url_env, "")
        model = os.environ.get(model_env, "") or model_default
        if not api_key and allow_empty_api_key:
            api_key = api_key_default
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            **kwargs,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.generate_many(
            prompt,
            n=1,
            system_prompt=system_prompt,
            temperature=temperature,
            extra_body=extra_body,
        )[0]

    def generate_many(
        self,
        prompt: str,
        n: int = 1,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        try:
            return self._generate_many_with_openai_sdk(
                prompt,
                n=n,
                system_prompt=system_prompt,
                temperature=temperature,
                extra_body=extra_body,
            )
        except ModuleNotFoundError:
            return self._generate_many_with_urllib(
                prompt,
                n=n,
                system_prompt=system_prompt,
                temperature=temperature,
                extra_body=extra_body,
            )

    def _messages(self, prompt: str, system_prompt: Optional[str] = None) -> list[dict[str, str]]:
        if system_prompt == "":
            return [{"role": "user", "content": prompt}]
        return [
            {
                "role": "system",
                "content": system_prompt or (
                    "You rewrite structured Social Theory-of-Mind event scripts "
                    "into concise, natural third-person stories. Preserve every "
                    "stated fact and do not introduce new characters or events."
                ),
            },
            {"role": "user", "content": prompt},
        ]

    def _generate_many_with_openai_sdk(
        self,
        prompt: str,
        *,
        n: int = 1,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        request_kwargs = {
            "model": self.model,
            "messages": self._messages(prompt, system_prompt=system_prompt),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "n": n,
        }
        if extra_body:
            request_kwargs["extra_body"] = extra_body
        response = client.chat.completions.create(**request_kwargs)
        return [(choice.message.content or "").strip() for choice in response.choices]

    def _generate_many_with_urllib(
        self,
        prompt: str,
        *,
        n: int = 1,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        payload = {
            "model": self.model,
            "messages": self._messages(prompt, system_prompt=system_prompt),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "n": n,
        }
        if extra_body:
            payload.update(extra_body)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM request failed with HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc.reason}") from exc

        try:
            choices = data["choices"]
            return [str(choice["message"]["content"]).strip() for choice in choices]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response shape: {data}") from exc
