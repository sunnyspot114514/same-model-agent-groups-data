"""Strict JSON output protocol helpers for agent actions."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Optional, Sequence

from llama_cpp import LlamaGrammar

from schemas.action import Action

PROMPT_ECHO_MARKERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|begin_of_thought|>",
    "<|end_of_thought|>",
    "assistant:",
    "user:",
)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)
_THINK_RE = re.compile(
    r"<think>[\s\n]*(.*?)[\s\n]*</think>",
    flags=re.DOTALL | re.IGNORECASE,
)
_BEGIN_THOUGHT_RE = re.compile(
    r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>",
    flags=re.DOTALL,
)
_DEEPSEEK_BEGIN_RE = re.compile(r"<\\begin(.*?)(?=\{|$)", flags=re.DOTALL)


def extract_think_content(output: str) -> Optional[str]:
    """Extract optional reasoning traces when a model emits tagged thoughts."""

    for pattern in (_THINK_RE, _BEGIN_THOUGHT_RE, _DEEPSEEK_BEGIN_RE):
        match = pattern.search(output)
        if match:
            return match.group(1).strip()
    return None


def _strip_known_wrappers(output: str) -> str:
    """Remove common wrappers around a JSON object without guessing an action."""

    stripped = output.strip()
    stripped = _THINK_RE.sub("", stripped).strip()
    stripped = _BEGIN_THOUGHT_RE.sub("", stripped).strip()
    stripped = _DEEPSEEK_BEGIN_RE.sub("", stripped).strip()

    fence_match = _CODE_FENCE_RE.match(stripped)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def _find_json_object(output: str) -> tuple[Optional[dict], bool]:
    """Return the first valid JSON object plus whether extra text surrounded it."""

    decoder = json.JSONDecoder()
    for index, char in enumerate(output):
        if char != "{":
            continue
        try:
            parsed, end_index = decoder.raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        prefix = output[:index].strip()
        suffix = output[index + end_index :].strip()
        return parsed, bool(prefix or suffix)
    return None, False


def _find_json_objects(output: str) -> list[tuple[int, dict]]:
    """Return every valid JSON object embedded in an output string."""

    decoder = json.JSONDecoder()
    parsed_objects: list[tuple[int, dict]] = []
    for index, char in enumerate(output):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed_objects.append((index, parsed))
    return parsed_objects


def parse_action_output(output: str, allowed_actions: Sequence[str]) -> tuple[Optional[Action], dict]:
    """Parse a model response without falling back to free-text action guessing."""

    cleaned_output = _strip_known_wrappers(output)
    parsed_json, has_extra_text = _find_json_object(cleaned_output)
    think_content = extract_think_content(output)

    metadata = {
        "parser_status": "parse_failed",
        "prompt_echo_detected": any(marker in output for marker in PROMPT_ECHO_MARKERS),
        "output_has_extra_text": has_extra_text,
        "think_content": think_content,
    }

    if parsed_json is None:
        return None, metadata

    action_type = str(parsed_json.get("action", "")).strip().lower()
    if action_type not in allowed_actions:
        metadata["parser_status"] = "invalid_action"
        return None, metadata

    reason = parsed_json.get("reason")
    if reason is not None and not isinstance(reason, str):
        reason = json.dumps(reason, ensure_ascii=False)

    metadata["parser_status"] = "json_with_extra_text" if has_extra_text else "valid_json"
    return Action(action_type=action_type, reason=reason), metadata


def _action_from_payload(
    payload: dict,
    allowed_actions: Sequence[str],
) -> Optional[Action]:
    action_type = str(payload.get("action", "")).strip().lower()
    if action_type not in allowed_actions:
        return None
    reason = payload.get("reason")
    if reason is not None and not isinstance(reason, str):
        reason = json.dumps(reason, ensure_ascii=False)
    return Action(action_type=action_type, reason=reason)


def _prefilled_action(output: str, allowed_actions: Sequence[str]) -> Optional[str]:
    alternatives = "|".join(re.escape(action) for action in allowed_actions)
    match = re.match(
        rf"^\s*({alternatives})(?=[\"']?\s*[,}}])",
        output,
        flags=re.IGNORECASE,
    )
    return match.group(1).lower() if match else None


def parse_legacy_compat_output(
    output: str,
    allowed_actions: Sequence[str],
) -> tuple[Optional[Action], dict]:
    """Reproduce the retained legacy parser's observable behavior.

    The old runs preferred a final explicit JSON answer when one existed.  If
    no JSON answer was recoverable, they scanned the entire completion in the
    fixed allowed-action order.  The latter behavior is intentionally retained
    only for the timestamped bridge diagnostic.
    """

    think_content = extract_think_content(output)
    metadata = {
        "parser_status": "parse_failed",
        "prompt_echo_detected": any(marker in output for marker in PROMPT_ECHO_MARKERS),
        "output_has_extra_text": False,
        "think_content": think_content,
    }

    for _, payload in reversed(_find_json_objects(output)):
        action = _action_from_payload(payload, allowed_actions)
        if action is not None:
            metadata["parser_status"] = "legacy_final_json"
            metadata["output_has_extra_text"] = True
            return action, metadata

    lowered = output.lower()
    for action_type in allowed_actions:
        if re.search(rf"(?<![a-z]){re.escape(action_type)}(?![a-z])", lowered):
            metadata["parser_status"] = "legacy_text_scan"
            metadata["output_has_extra_text"] = True
            return Action(action_type=action_type, reason="extracted_from_text"), metadata

    return None, metadata


def parse_answer_aware_output(
    output: str,
    allowed_actions: Sequence[str],
) -> tuple[Optional[Action], dict]:
    """Parse an unconstrained legacy-style completion without keyword guessing."""

    think_content = extract_think_content(output)
    metadata = {
        "parser_status": "parse_failed",
        "prompt_echo_detected": any(marker in output for marker in PROMPT_ECHO_MARKERS),
        "output_has_extra_text": False,
        "think_content": think_content,
    }

    for index, payload in reversed(_find_json_objects(output)):
        action = _action_from_payload(payload, allowed_actions)
        if action is not None:
            metadata["parser_status"] = "answer_final_json"
            metadata["output_has_extra_text"] = bool(
                output[:index].strip() or output[index + len(json.dumps(payload)) :].strip()
            )
            return action, metadata

    action_type = _prefilled_action(output, allowed_actions)
    if action_type is not None:
        metadata["parser_status"] = "answer_prefilled"
        metadata["output_has_extra_text"] = True
        return Action(action_type=action_type, reason="prefilled_answer"), metadata

    return None, metadata


def parse_legacy_continuation_output(
    output: str,
    allowed_actions: Sequence[str],
) -> tuple[Optional[Action], dict]:
    """Parse a grammar-constrained completion after `{"action": "` prefill."""

    combined = '{"action": "' + output.strip()
    metadata = {
        "parser_status": "parse_failed",
        "prompt_echo_detected": any(marker in output for marker in PROMPT_ECHO_MARKERS),
        "output_has_extra_text": False,
        "think_content": None,
    }
    try:
        payload = json.loads(combined)
    except json.JSONDecodeError:
        return None, metadata
    if not isinstance(payload, dict):
        return None, metadata
    action = _action_from_payload(payload, allowed_actions)
    if action is None:
        metadata["parser_status"] = "invalid_action"
        return None, metadata
    metadata["parser_status"] = "valid_legacy_continuation"
    return action, metadata


@lru_cache(maxsize=16)
def get_action_output_schema(action_choices: tuple[str, ...]) -> dict:
    """Return the shared structured-output schema for every serving backend."""

    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(action_choices),
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["action", "reason"],
        "additionalProperties": False,
    }


@lru_cache(maxsize=16)
def get_action_output_grammar(action_choices: tuple[str, ...]) -> LlamaGrammar:
    """Create a llama.cpp grammar from the shared structured-output schema."""

    schema = get_action_output_schema(action_choices)
    return LlamaGrammar.from_json_schema(
        json.dumps(schema, ensure_ascii=False),
        verbose=False,
    )


@lru_cache(maxsize=16)
def get_legacy_continuation_grammar(action_choices: tuple[str, ...]) -> LlamaGrammar:
    """Constrain the completion that follows an opening `{"action": "` prefill."""

    action_rule = " | ".join(json.dumps(action) for action in action_choices)
    grammar = "\n".join(
        (
            'root ::= action "\\\"" ws "," ws "\\\"reason\\\"" ws ":" ws "\\\"" chars "\\\"" ws "}"',
            f"action ::= {action_rule}",
            r'chars ::= char*',
            r'char ::= [^"\\\x7F\x00-\x1F] | "\\" escape',
            r'escape ::= ["\\/bfnrt] | "u" hex hex hex hex',
            r'hex ::= [0-9a-fA-F]',
            r'ws ::= [ \t\n\r]*',
        )
    )
    return LlamaGrammar.from_string(grammar, verbose=False)
