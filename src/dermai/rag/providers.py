"""Multimodal LLM providers behind one interface.

Stage 3 needs a model that can read an image and text together. Which vendor supplies
it is an implementation detail, so it sits behind a Protocol: the advisor builds the
grounded context and the safety rules, the provider only ships bytes to an endpoint.

That boundary matters for the thesis as much as the code. The measured contribution --
the classifier, the calibration, the retrieval -- must not be entangled with a vendor
choice, or "we swapped the LLM" becomes indistinguishable from "we changed the method".
Both providers receive byte-identical system prompts and context.
"""

from __future__ import annotations

import os
from typing import Protocol


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, context: str, image_b64: str, media_type: str) -> str: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-8")

    def complete(self, system: str, context: str, image_b64: str, media_type: str) -> str:
        from anthropic import Anthropic  # noqa: PLC0415

        client = Anthropic(api_key=self.api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=900,
            system=system,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": context},
                    ],
                }
            ],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


# Model families that spend tokens on hidden reasoning before emitting any output.
# They take `max_completion_tokens` (not `max_tokens`), and that budget covers the
# reasoning too -- which is a trap: measured on gpt-5, a one-sentence answer burned
# 128 reasoning tokens before its first output token, so a 100-token cap returned an
# empty string with no error. Budget generously and check for empties.
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self.api_key = api_key
        # Overridable: model availability differs per account, and the vendor renames
        # things faster than this file gets updated.
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5")

    @property
    def _is_reasoning(self) -> bool:
        return self.model.startswith(_REASONING_PREFIXES)

    def complete(self, system: str, context: str, image_b64: str, media_type: str) -> str:
        from openai import OpenAI  # noqa: PLC0415

        client = OpenAI(api_key=self.api_key)
        # Reasoning models need headroom for thinking on top of the ~250 tokens the
        # answer itself needs; non-reasoning models would just waste the ceiling.
        budget = (
            {"max_completion_tokens": 2500} if self._is_reasoning else {"max_tokens": 900}
        )
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        # OpenAI takes the image as a data: URI rather than a base64 block.
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                        },
                        {"type": "text", "text": context},
                    ],
                },
            ],
            **budget,
        )
        text = resp.choices[0].message.content or ""
        if not text.strip():
            # Silent empties are the reasoning-budget failure. Say so rather than
            # letting the UI render a blank card.
            raise RuntimeError(
                f"{self.model} returned no text (finish_reason="
                f"{resp.choices[0].finish_reason}); the token budget was likely "
                f"consumed by reasoning tokens"
            )
        return text


def resolve_provider(explicit: str | None = None) -> LLMProvider | None:
    """Pick a provider from the environment.

    Returns None when no key is configured -- stage 3 then degrades to classifier
    output plus retrieved sources, which is the part with measured accuracy anyway.
    """
    want = (explicit or os.environ.get("DERMAI_LLM", "")).lower()

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if want == "anthropic" and anthropic_key:
        return AnthropicProvider(anthropic_key)
    if want == "openai" and openai_key:
        return OpenAIProvider(openai_key)
    if want:
        return None  # asked for a provider whose key is absent: fail loudly, not silently

    if openai_key:
        return OpenAIProvider(openai_key)
    if anthropic_key:
        return AnthropicProvider(anthropic_key)
    return None
