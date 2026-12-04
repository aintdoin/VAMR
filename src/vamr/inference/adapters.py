"""Small OpenAI-compatible controller and JSON-over-HTTP tool adapters."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from ..types import (
    PolicyDecision,
    Question,
    Task,
    ToolCall,
    ToolName,
    ToolObservation,
)
from .protocol import parse_policy_response


def _post_json(
    url: str,
    value: Mapping[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 600.0,
    max_retries: int = 3,
    retry_initial_delay_s: float = 1.0,
    retry_max_delay_s: float = 8.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if max_retries < 0 or retry_initial_delay_s < 0 or retry_max_delay_s < 0:
        raise ValueError("HTTP retry settings must be non-negative")
    body = json.dumps(value, ensure_ascii=False).encode("utf-8")
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url, data=body, headers=headers, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError(f"expected JSON object from {url}")
            return payload
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            transient = exc.code in {408, 409, 425, 429} or exc.code >= 500
            error = RuntimeError(f"HTTP {exc.code} from {url}: {detail[:1000]}")
            if not transient or attempt >= max_retries:
                raise error from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = RuntimeError(f"transient HTTP failure from {url}: {exc}")
            if attempt >= max_retries:
                raise error from exc
        delay = min(retry_max_delay_s, retry_initial_delay_s * (2 ** attempt))
        if delay > 0:
            time.sleep(delay)
    raise AssertionError("HTTP retry loop exhausted without returning or raising")


class OpenAICompatiblePolicy:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_s: float = 600.0,
        max_retries: int = 3,
        retry_initial_delay_s: float = 1.0,
        retry_max_delay_s: float = 8.0,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_initial_delay_s = retry_initial_delay_s
        self.retry_max_delay_s = retry_max_delay_s

    def act(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        active_qids: Sequence[str],
    ) -> PolicyDecision:
        del active_qids
        payload = _post_json(
            self.url,
            {
                "model": self.model,
                "messages": [dict(message) for message in messages],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            api_key=self.api_key,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_initial_delay_s=self.retry_initial_delay_s,
            retry_max_delay_s=self.retry_max_delay_s,
        )
        try:
            text = str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("controller response has no message content") from exc
        try:
            action = parse_policy_response(text)
            format_error = ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            from ..types import PolicyAction
            action = PolicyAction(reasoning="The generated action could not be parsed.")
            format_error = f"{type(exc).__name__}: {exc}"
        return PolicyDecision(
            action=action, raw_response=text, format_error=format_error,
        )


class HTTPToolExecutor:
    """Delegate perception to a service with three narrow JSON endpoints.

    The service receives video_path and an already validated call. It returns
    story, per_question, transcript, and processed_frames fields. VAMR itself
    stays independent of video codecs, cloud vendors, and benchmark layouts.
    """

    _PATHS = {
        ToolName.QA_INSPECTOR: "/qa-inspector",
        ToolName.FINE_GRAINED_QA: "/fine-grained-qa",
        ToolName.ASR: "/asr",
    }

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 900.0,
        max_retries: int = 3,
        retry_initial_delay_s: float = 1.0,
        retry_max_delay_s: float = 8.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_initial_delay_s = retry_initial_delay_s
        self.retry_max_delay_s = retry_max_delay_s

    def execute(
        self,
        task: Task,
        call: ToolCall,
        questions: Sequence[Question],
    ) -> ToolObservation:
        payload = _post_json(
            self.base_url + self._PATHS[call.tool],
            {
                "video_id": task.video_id,
                "video_path": task.video_path,
                "call": call.to_dict(),
                "questions": [
                    {
                        "qid": question.qid,
                        "text": question.text,
                        "options": list(question.options),
                    }
                    for question in questions
                ],
            },
            api_key=self.api_key,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            retry_initial_delay_s=self.retry_initial_delay_s,
            retry_max_delay_s=self.retry_max_delay_s,
        )
        per_question = payload.get("per_question") or {}
        if not isinstance(per_question, dict):
            raise RuntimeError("tool per_question output must be an object")
        return ToolObservation(
            call=call,
            story=str(payload.get("story") or ""),
            per_question={str(key): str(value) for key, value in per_question.items()},
            transcript=str(payload.get("transcript") or ""),
            processed_frames=int(payload.get("processed_frames") or 0),
            error=str(payload.get("error") or ""),
            duplicate=bool(payload.get("duplicate", False)),
        )
