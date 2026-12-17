"""Lightweight HTTP client for local Ollama (text and vision-language models)."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image


def encode_rgb_png_base64(rgb_frame: np.ndarray, max_width: int = 640) -> str:
    """Encode an RGB uint8 frame to a downscaled PNG base64 string for Ollama vision models."""
    img = Image.fromarray(rgb_frame.astype(np.uint8), mode="RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.Resampling.BILINEAR)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OllamaClient:
    """Synchronous HTTP client for a local Ollama server."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_sec: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        )

    def list_models(self) -> list[str]:
        """Return installed model names from Ollama `/api/tags`, or [] if unreachable."""
        try:
            with self._client() as client:
                resp = client.get("/api/tags")
                resp.raise_for_status()
                data = resp.json()
            return [str(m["name"]) for m in data.get("models", []) if "name" in m]
        except (httpx.HTTPError, ValueError):
            return []

    def is_available(self) -> bool:
        try:
            with self._client() as client:
                resp = client.get("/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def chat(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        rgb_image: np.ndarray | None = None,
        json_format: bool = False,
        think: bool | None = False,
    ) -> str:
        """Send a chat completion request (optionally multimodal) to Ollama `/api/chat`."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if rgb_image is not None:
            user_msg["images"] = [encode_rgb_png_base64(rgb_image)]
        messages.append(user_msg)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if json_format:
            payload["format"] = "json"
        if think is not None:
            payload["think"] = think

        with self._client() as client:
            resp = client.post("/api/chat", json=payload)
            if resp.status_code == 400 and "think" in payload:
                payload.pop("think")
                resp = client.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()

    def chat_json(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        rgb_image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Call Ollama with `format=json` and parse the resulting JSON object."""
        raw = self.chat(
            model=model,
            prompt=prompt,
            system=system,
            rgb_image=rgb_image,
            json_format=True,
        )
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            # Best-effort extraction if model wrapped JSON in markdown fences
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                return dict(json.loads(raw[start : end + 1]))
            raise
