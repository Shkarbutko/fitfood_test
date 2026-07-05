from __future__ import annotations

import json
from typing import Any

import httpx

from app.services.cache.provider_cache import JsonContainer
from app.services.llm.minimax import MiniMaxJsonResult
from app.services.provider_models import ProviderServiceError


class OpenAICompatibleChatService:
    def __init__(
        self,
        *,
        http_client: httpx.Client,
        base_url: str,
        api_key: str,
        model: str,
    ) -> None:
        self._http_client = http_client
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self._model = model.strip()

    @property
    def model(self) -> str:
        return self._model

    def complete_json(
        self,
        *,
        messages: list[dict[str, Any]],
        max_completion_tokens: int = 2000,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> MiniMaxJsonResult:
        if not self._api_key:
            raise ProviderServiceError("OpenAI-compatible API key is not configured")
        if not self._model:
            raise ProviderServiceError("OpenAI-compatible model is not configured")

        normalized_messages = self._ensure_json_instruction(messages)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": normalized_messages,
            "temperature": temperature,
            "top_p": top_p,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_completion_tokens,
        }

        response_payload = self._post_with_retries(payload)
        raw_content = self._content_from_response(response_payload)
        output_json = self._parse_json_content(raw_content)

        usage = response_payload.get("usage", {})
        usage_payload = usage if isinstance(usage, dict) else {}

        return MiniMaxJsonResult(
            output_json=output_json,
            input_tokens=self._as_int(usage_payload.get("prompt_tokens")),
            output_tokens=self._as_int(usage_payload.get("completion_tokens")),
            total_tokens=self._as_int(usage_payload.get("total_tokens")),
            raw_content=raw_content,
        )

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []

        attempts.append(dict(payload))

        legacy_tokens_payload = dict(payload)
        legacy_tokens_payload["max_tokens"] = legacy_tokens_payload.pop(
            "max_completion_tokens",
            2000,
        )
        attempts.append(legacy_tokens_payload)

        no_response_format_payload = dict(payload)
        no_response_format_payload.pop("response_format", None)
        attempts.append(no_response_format_payload)

        last_status = 0
        last_body = ""

        for attempt_payload in attempts:
            try:
                response = self._http_client.post(
                    f"{self._base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=attempt_payload,
                    timeout=90.0,
                )

                if response.status_code < 400:
                    result = response.json()
                    if not isinstance(result, dict):
                        raise ProviderServiceError(
                            "OpenAI-compatible response was not a JSON object"
                        )
                    return result

                last_status = response.status_code
                last_body = response.text

            except httpx.HTTPError as exc:
                raise ProviderServiceError(
                    f"OpenAI-compatible request failed: {exc}"
                ) from exc

        raise ProviderServiceError(
            f"OpenAI-compatible request failed: {last_status} {last_body}"
        )

    def _ensure_json_instruction(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        has_json_word = "json" in json.dumps(messages, ensure_ascii=False).lower()
        if has_json_word:
            return messages

        return [
            {
                "role": "system",
                "content": (
                    "Return ONLY valid json. "
                    "Do not use markdown. "
                    "Do not explain anything."
                ),
            },
            *messages,
        ]

    def _content_from_response(self, response_payload: object) -> str:
        if not isinstance(response_payload, dict):
            raise ProviderServiceError("OpenAI-compatible response was not a JSON object")

        choices = response_payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderServiceError("OpenAI-compatible response did not include choices")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ProviderServiceError("OpenAI-compatible response choice was invalid")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ProviderServiceError("OpenAI-compatible response message was invalid")

        content = message.get("content")

        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
                    elif isinstance(part.get("content"), str):
                        text_parts.append(part["content"])
            joined = "".join(text_parts).strip()
            if joined:
                return joined

        raise ProviderServiceError("OpenAI-compatible response content was empty")

    def _parse_json_content(self, raw_content: str) -> JsonContainer:
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed = json.loads(self._extract_json_slice(raw_content))

        if not isinstance(parsed, (dict, list)):
            raise ProviderServiceError(
                "OpenAI-compatible response JSON must be an object or array"
            )
        return parsed

    def _extract_json_slice(self, raw_content: str) -> str:
        object_start = raw_content.find("{")
        array_start = raw_content.find("[")
        starts = [index for index in (object_start, array_start) if index >= 0]

        if not starts:
            raise ProviderServiceError("OpenAI-compatible response did not contain JSON")

        start = min(starts)

        if raw_content[start] == "{":
            end = raw_content.rfind("}")
        else:
            end = raw_content.rfind("]")

        if end < start:
            raise ProviderServiceError("OpenAI-compatible response JSON was incomplete")

        return raw_content[start : end + 1]

    def _as_int(self, value: object) -> int:
        return int(value) if isinstance(value, int) else 0