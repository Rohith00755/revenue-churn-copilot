"""Pluggable LLM client supporting Google Gemini API / Vertex AI with transparent local fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests

from revguard.config import Settings, get_settings


@dataclass(frozen=True)
class LLMResponse:
    """Standardized LLM completion envelope."""

    text: str
    provider: str
    model: str
    latency_ms: float
    used_fallback: bool = False


class GeminiLLMClient:
    """Calls Gemini API (SDK or REST) when configured; returns None or fallback signal otherwise."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.cfg = settings or get_settings()

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.cfg.gemini_api_key.strip())

    def is_live_enabled(self) -> bool:
        if self.cfg.llm_provider == "fallback":
            return False
        if self.cfg.llm_provider in ("gemini", "auto"):
            return self.has_gemini_key
        return False

    def generate(
        self,
        prompt: str,
        system_instruction: str = "",
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse | None:
        """Attempt live Gemini generation; return None if offline/unconfigured so callers use deterministic fallback."""
        if not self.is_live_enabled():
            return None

        t0 = time.perf_counter()
        # Prefer official google-genai SDK if installed
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]

            client = genai.Client(api_key=self.cfg.gemini_api_key)
            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                system_instruction=system_instruction or None,
            )
            resp = client.models.generate_content(
                model=self.cfg.gemini_model,
                contents=prompt,
                config=config,
            )
            text = (resp.text or "").strip()
            if text:
                return LLMResponse(
                    text=text,
                    provider="gemini-sdk",
                    model=self.cfg.gemini_model,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    used_fallback=False,
                )
        except ImportError:
            pass
        except Exception:
            if self.cfg.llm_provider == "gemini":
                raise

        # Fallback to official Gemini REST endpoint using requests
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.cfg.gemini_model}:generateContent"
            )
            payload: dict = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_output_tokens,
                },
            }
            if system_instruction:
                payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

            resp = requests.post(
                url,
                params={"key": self.cfg.gemini_api_key},
                json=payload,
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return LLMResponse(
                        text=text,
                        provider="gemini-rest",
                        model=self.cfg.gemini_model,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        used_fallback=False,
                    )
        except Exception:
            if self.cfg.llm_provider == "gemini":
                raise
        return None
