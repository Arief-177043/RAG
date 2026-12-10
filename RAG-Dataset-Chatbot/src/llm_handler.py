"""Groq LLM integration with resilient error handling."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq, APIConnectionError, APIStatusError, RateLimitError

from src.prompt_template import FALLBACK_RESPONSE, SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

load_dotenv()

AVAILABLE_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 60


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns an invalid response."""


class LLMAuthError(LLMError):
    """Raised when the API key is missing or rejected."""


@dataclass
class LLMResponse:
    answer: str
    model: str
    latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    fallback: bool = False


def _extract_error_text(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and body.get("error"):
        message = body["error"]
        if isinstance(message, dict):
            message = message.get("message", "")
        return f"HTTP {status}: {message}"
    return str(exc) or exc.__class__.__name__


def get_client(api_key: Optional[str] = None) -> Groq:
    """Create a Groq client; the key comes from the argument or the environment."""
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMAuthError(
            "GROQ_API_KEY is not set. Add your key to the .env file "
            "(see .env.example). Get a free key at https://console.groq.com/keys"
        )
    if "your_groq_api_key_here" in key:
        raise LLMAuthError(
            "GROQ_API_KEY still contains the placeholder value. "
            "Replace it with your real key in the .env file."
        )
    return Groq(api_key=key, timeout=REQUEST_TIMEOUT_SECONDS)


def validate_key(api_key: Optional[str] = None) -> Dict[str, Any]:
    """Check that the configured key works by listing models (no token cost)."""
    try:
        client = get_client(api_key)
        client.models.list()
        return {"ok": True, "message": "Connected"}
    except LLMAuthError as exc:
        return {"ok": False, "message": str(exc)}
    except APIConnectionError:
        return {"ok": False, "message": "Network error: could not reach Groq."}
    except APIStatusError as exc:
        return {"ok": False, "message": _extract_error_text(exc)}
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "message": f"Unexpected error: {exc}"}


def generate_answer(
    question: str,
    retrieved: List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    max_tokens: int = 600,
) -> LLMResponse:
    """Call Groq with ONLY the system prompt, retrieved context and question.

    Retries transient failures with backoff. Returns the raw answer string;
    grounding is enforced by the retriever threshold and checked separately.
    """
    if not retrieved:
        # Never call the LLM with empty context: answer deterministically.
        return LLMResponse(
            answer=FALLBACK_RESPONSE, model=model, latency_ms=0.0, fallback=True
        )
    if not question or not str(question).strip():
        return LLMResponse(
            answer=FALLBACK_RESPONSE, model=model, latency_ms=0.0, fallback=True
        )

    client = get_client(api_key)
    user_prompt = build_user_prompt(question, retrieved)
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        started = time.perf_counter()
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.1,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            answer = (completion.choices[0].message.content or "").strip()
            if not answer:
                answer = FALLBACK_RESPONSE
            usage = getattr(completion, "usage", None)
            return LLMResponse(
                answer=answer,
                model=model,
                latency_ms=latency_ms,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                fallback=answer == FALLBACK_RESPONSE,
            )
        except LLMAuthError:
            raise  # No point retrying a bad key.
        except RateLimitError as exc:
            last_error = exc
            logger.warning("Groq rate limit (attempt %d/%d)", attempt, MAX_RETRIES)
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except (APIConnectionError, APIStatusError) as exc:
            last_error = exc
            logger.warning(
                "Groq API error (attempt %d/%d): %s", attempt, MAX_RETRIES, exc
            )
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise LLMError(
        f"Groq API failed after {MAX_RETRIES} attempts: "
        f"{_extract_error_text(last_error) if last_error else 'unknown error'}"
    )
