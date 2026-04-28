"""
Local LLM client using raw HTTP requests (urllib) to the local
OpenAI-compatible endpoint.

No cloud models. No external providers.
All calls go to http://127.0.0.1:8080/v1 only.
Reasoning model awareness: falls back to reasoning_content if
content is empty.
"""

import json
import logging
import time
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LocalLLM:
    """Client for a local OpenAI-compatible LLM endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local-not-needed",
        model: str = "Qwen3.6-35B-A3B-APEX-I-Balanced.gguf",
        temperature: float = 0.2,
        top_p: float = 0.8,
        max_tokens: int = 8192,
        timeout: int = 600,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

        logger.info(
            f"Initialising LocalLLM: endpoint={base_url}, "
            f"model={model}, temp={temperature}, top_p={top_p}, "
            f"timeout={timeout}s"
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        label: str = "unspecified",
    ) -> str:
        """
        Send a chat completion request to the local LLM.

        Args:
            messages: Conversation messages (role/content pairs).
            system_prompt: Optional system message prepended to messages.
            label: Short label for logging (e.g. "paper_card", "chunk_1").

        Returns:
            The model's response text.
        """
        full_messages: List[Dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": full_messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }

        response_text, duration, success, error = self._call_with_retry(body, label)
        return response_text

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        label: str = "unspecified",
    ) -> Dict[str, Any]:
        """
        Send a chat request and parse the response as JSON.

        The system prompt should instruct the model to return valid JSON.
        Returns a dict.  On parse failure, returns {"_parse_error": ..., "_raw": ...}
        """
        response = self.chat(
            messages=messages,
            system_prompt=system_prompt,
            label=label,
        )

        # Try to extract JSON from the response (handle various wrappings)
        cleaned = response.strip()
        # Remove markdown code fences if present
        if cleaned.startswith("```"):
            # Find the first { or [ after ```
            start = cleaned.find("{")
            if start == -1:
                start = cleaned.find("[")
            if start >= 0:
                cleaned = cleaned[start:]
            # Remove trailing ```
            end = cleaned.rfind("}")
            if end == -1:
                end = cleaned.rfind("]")
            if end >= 0:
                cleaned = cleaned[: end + 1]

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error in '{label}': {e}")
            logger.debug(f"Raw response: {response[:500]}")
            return {"_parse_error": str(e), "_raw": response[:2000]}

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _call_with_retry(self, body: Dict[str, Any], label: str):
        """Execute the API call with retry logic."""
        last_error: Optional[str] = None

        for attempt in range(1, self.max_retries + 1):
            start = time.time()
            try:
                logger.debug(f"LLM call '{label}' attempt {attempt}/{self.max_retries}")

                response_text = self._raw_request(body)
                elapsed = (time.time() - start) * 1000

                logger.info(
                    f"LLM '{label}' succeeded in {elapsed:.0f}ms "
                    f"(attempt {attempt})"
                )
                return response_text, elapsed, True, None

            except Exception as e:
                elapsed = (time.time() - start) * 1000
                last_error = f"{type(e).__name__}: {e}"
                logger.warning(
                    f"LLM '{label}' failed attempt {attempt} "
                    f"({elapsed:.0f}ms): {last_error}"
                )
                if attempt < self.max_retries:
                    # Exponential backoff
                    sleep_s = min(2 ** attempt, 30)
                    time.sleep(sleep_s)

        elapsed = ...  # won't be used
        error_msg = (
            f"All {self.max_retries} retries failed. Last: {last_error}"
        )
        logger.error(f"LLM '{label}' failed: {error_msg}")
        return f"[ERROR: {error_msg}]", 0.0, False, error_msg

    def _raw_request(self, body: Dict[str, Any]) -> str:
        """
        Send a raw HTTP POST to the LLM endpoint and extract the response text.

        Handles reasoning models: if content is empty, falls back to
        reasoning_content.
        """
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key and self.api_key != "local-not-needed":
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=data, headers=headers)

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")

        result = json.loads(raw)
        choice = result["choices"][0]
        message = choice["message"]

        # Try content first, then reasoning_content for reasoning models
        text = message.get("content") or ""
        if not text:
            text = message.get("reasoning_content") or ""

        return text