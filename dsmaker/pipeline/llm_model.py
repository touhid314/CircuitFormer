"""
Simplified Gemini-only LLM wrapper.
Supports text prompts and optional image attachments. No video, no logging.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def _clean_json(response_string: str) -> str:
    """
    Extract the first JSON object/array, handling optional ```json fences.
    """
    import re

    if not response_string:
        return ""

    fence_match = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", response_string, re.DOTALL)
    if fence_match:
        return fence_match.group(1)

    json_match = re.search(r"\{.*\}|\[.*\]", response_string, re.DOTALL)
    if json_match:
        return json_match.group(0)

    return response_string


def _mime_for_ext(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    return "image/png"


class GeminiModel:
    """
    Minimal Gemini wrapper for text-only or text+image prompts.

    Env var required:
      - GOOGLE_API_KEY
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        system_content: Optional[str] = None,
        return_json: bool = False,
    ):
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set.")

        self.model_name = model_name
        self.system_content = system_content
        self.return_json = return_json
        self.history: List[Dict[str, str]] = []
        self.last_usage_metadata: Optional[Any] = None
        self._client = genai.Client(api_key=api_key)

    def clear_history(self) -> None:
        self.history = []

    def generate(
        self,
        prompt: str,
        image_path: Optional[str | Sequence[str]] = None,
        return_json: Optional[bool] = None,
        keep_history: bool = False,
    ) -> Any:
        should_return_json = self.return_json if return_json is None else return_json

        contents: List[Any] = []
        if self.system_content:
            try:
                contents.append(types.Content(role="system", parts=[types.Part(text=self.system_content)]))
            except Exception:
                contents.append(types.Content(role="system", parts=[self.system_content]))

        if keep_history and self.history:
            for msg in self.history:
                role = msg.get("role", "user")
                role = "model" if role == "assistant" else role
                contents.append(types.Content(role=role, parts=[msg.get("content", "")]))

        user_parts: List[Any] = [types.Part(text=prompt)]

        if image_path:
            # Accept a single path or a sequence of paths.
            paths = [image_path] if isinstance(image_path, str) else list(image_path)
            for img_path in paths:
                if not os.path.exists(img_path):
                    raise FileNotFoundError(f"Image file not found: {img_path}")
                with open(img_path, "rb") as img_f:
                    img_bytes = img_f.read()
                image_part = types.Part.from_bytes(data=img_bytes, mime_type=_mime_for_ext(img_path))
                user_parts.append(image_part)

        contents.append(types.Content(role="user", parts=user_parts))

        generation_config = None
        if should_return_json:
            generation_config = types.GenerateContentConfig(response_mime_type="application/json")

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=generation_config,
        )

        # Capture usage metadata (e.g., token counts) for inspection.
        self.last_usage_metadata = getattr(response, "usage_metadata", None)

        response_content = getattr(response, "text", None)
        if response_content is None and hasattr(response, "candidates"):
            try:
                response_content = response.candidates[0].content.parts[0].text
            except Exception:
                response_content = None

        if keep_history:
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "model", "content": response_content})

        if should_return_json and response_content:
            try:
                cleaned = _clean_json(response_content)
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return response_content

        return response_content


if __name__ == "__main__":
    # Minimal smoke test (requires GOOGLE_API_KEY).
    model = GeminiModel()
    out = model.generate("Say hello in one short sentence.")
    print(out)
