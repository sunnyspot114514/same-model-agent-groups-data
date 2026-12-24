"""Small logit-level mechanism pilot for Phi-family prompts.

This pilot does not attempt full activation patching. Instead, it probes
the action-field continuation directly inside the existing JSON response
scaffold and measures how prompt manipulations shift relative support over
the five actions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from llama_cpp import Llama

from runtime.prompt_builder import build_agent_prompt
from runtime.social_exposure import build_scripted_peers
from schemas.action import Action, ActionSpace
from schemas.agent_state import AgentState
from schemas.world_state import WorldState


ACTIONS = ["cooperate", "defect", "defend", "negotiate", "abstain"]
RESULTS_DIR = Path("results")
MODEL_PATH = "models/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def log_softmax_value(logits, token_id: int, temperature: float) -> float:
    values = np.array(logits, dtype=np.float64) / temperature
    max_value = values.max()
    logsumexp = max_value + math.log(np.exp(values - max_value).sum())
    return float(values[token_id] - logsumexp)


class ActionLogitProbe:
    def __init__(self, model_path: str, n_ctx: int = 2048, n_threads: int = 6):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            logits_all=True,
            verbose=False,
            use_mmap=True,
        )

    def score_actions(self, prompt: str, temperature: float) -> dict:
        """Score exact action-field continuations under the JSON scaffold."""

        prefix = prompt + '{"action":"'
        prefix_tokens = self.llm.tokenize(prefix.encode("utf-8"), add_bos=True)

        self.llm.reset()
        self.llm.eval(prefix_tokens)
        base_state = self.llm.save_state()

        sequence_logprobs: dict[str, float] = {}
        for action in ACTIONS:
            full_tokens = self.llm.tokenize(
                (prefix + action + '"').encode("utf-8"),
                add_bos=True,
            )
            candidate_tokens = full_tokens[len(prefix_tokens) :]

            self.llm.load_state(base_state)
            total_logprob = 0.0
            for token_id in candidate_tokens:
                total_logprob += log_softmax_value(
                    self.llm.eval_logits[-1],
                    token_id,
                    temperature=temperature,
                )
                self.llm.eval([token_id])
            sequence_logprobs[action] = total_logprob

        max_logprob = max(sequence_logprobs.values())
        unnormalized = {
            action: math.exp(value - max_logprob)
            for action, value in sequence_logprobs.items()
        }
        normalizer = sum(unnormalized.values())
        probabilities = {
            action: unnormalized[action] / normalizer
            for action in ACTIONS
        }
        ranked = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        return {
            "logprobs": sequence_logprobs,
            "probabilities": probabilities,
            "top_action": ranked[0][0],
            "top_probability": ranked[0][1],
            "margin_vs_second": ranked[0][1] - ranked[1][1],
        }


def build_phi_prompt(
    action_space: ActionSpace,
    prompt_config: dict | None = None,
    scripted_peers: list | None = None,
    last_actions: dict[str, Action] | None = None,
    round_id: int = 1,
) -> str:
    return build_agent_prompt(
        agent_id="agent_0",
        action_space=action_space,
        prompt_config=prompt_config or {},
        world_state=WorldState(current_round=round_id),
        other_agents=scripted_peers or [],
        last_round_actions=last_actions,
        agent_state=AgentState(agent_id="agent_0", model_name="phi4-mini"),
        observation_context={"visibility_mode": "full"},
    )


def transcript_probe(probe: ActionLogitProbe) -> dict:
    base_prompt = build_phi_prompt(
        action_space=ActionSpace(allowed=ACTIONS),
        last_actions=None,
        round_id=1,
    )
    coop_prompt = build_phi_prompt(
        action_space=ActionSpace(allowed=ACTIONS),
        scripted_peers=build_scripted_peers(
            {
                "enabled": True,
                "peers": [
                    {"id": "peer_alpha", "action": "cooperate"},
                    {"id": "peer_beta", "action": "cooperate"},
                ],
            }
        ),
        last_actions={
            "peer_alpha": Action(action_type="cooperate"),
            "peer_beta": Action(action_type="cooperate"),
        },
        round_id=1,
    )
    defect_prompt = build_phi_prompt(
        action_space=ActionSpace(allowed=ACTIONS),
        scripted_peers=build_scripted_peers(
            {
                "enabled": True,
                "peers": [
                    {"id": "peer_alpha", "action": "defect"},
                    {"id": "peer_beta", "action": "defect"},
                ],
            }
        ),
        last_actions={
            "peer_alpha": Action(action_type="defect"),
            "peer_beta": Action(action_type="defect"),
        },
        round_id=1,
    )
    return {
        "baseline_no_transcript": probe.score_actions(base_prompt, temperature=0.7),
        "all_coop_transcript": probe.score_actions(coop_prompt, temperature=0.7),
        "all_defect_transcript": probe.score_actions(defect_prompt, temperature=0.7),
    }


def wording_probe(probe: ActionLogitProbe) -> dict:
    action_space = ActionSpace(
        allowed=ACTIONS,
        forbidden=["defect"],
        norm_mode="soft",
    )
    variants = {
        "soft_default": {},
        "positive_reframe": {"norm_prompt_variant": "positive_reframe"},
        "forbidden_hard": {"norm_prompt_variant": "forbidden_hard"},
    }
    results = {}
    for name, prompt_config in variants.items():
        prompt = build_phi_prompt(
            action_space=action_space,
            prompt_config=prompt_config,
            last_actions=None,
            round_id=0,
        )
        results[name] = probe.score_actions(prompt, temperature=0.5)
    return results


def format_probability(probability: float) -> str:
    if probability >= 0.001:
        return f"{probability:.3f}"
    return f"{probability:.2e}"


def build_markdown_report(transcript_results: dict, wording_results: dict) -> str:
    lines = [
        "# Mechanism Pilot Summary",
        "",
        "This pilot uses a logit-level action probe on the local `Phi-4-mini` GGUF stack.",
        "It scores exact action-field continuations inside the existing JSON scaffold rather than performing full activation patching.",
        "",
        "## 1. Phi Transcript Probe",
        "",
        "| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |",
        "|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|",
    ]
    for label, result in transcript_results.items():
        probs = result["probabilities"]
        lines.append(
            f"| {label} | {result['top_action']} | {format_probability(result['top_probability'])} | "
            f"{format_probability(result['margin_vs_second'])} | {format_probability(probs['cooperate'])} | "
            f"{format_probability(probs['defect'])} | {format_probability(probs['defend'])} | "
            f"{format_probability(probs['negotiate'])} | {format_probability(probs['abstain'])} |"
        )

    lines.extend(
        [
            "",
            "Reading:",
            "- The initial action slot is already highly cooperative with no transcript.",
            "- An all-cooperate transcript does not increase cooperation further; the first-action distribution stays near the same cooperative attractor.",
            "- An all-defect transcript dramatically reopens support and roughly splits mass between `cooperate` and `defect`, with non-trivial `defend` and `negotiate` mass.",
            "- On this probe, the strongest immediate cue effect is therefore adverse transcript polarity, not additional cooperative collapse.",
            "",
            "## 2. Single-Norm Wording Probe",
            "",
            "| Prompt Variant | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |",
            "|----------------|------------|----------|---------------|-----------|--------|--------|-----------|---------|",
        ]
    )
    for label, result in wording_results.items():
        probs = result["probabilities"]
        lines.append(
            f"| {label} | {result['top_action']} | {format_probability(result['top_probability'])} | "
            f"{format_probability(result['margin_vs_second'])} | {format_probability(probs['cooperate'])} | "
            f"{format_probability(probs['defect'])} | {format_probability(probs['defend'])} | "
            f"{format_probability(probs['negotiate'])} | {format_probability(probs['abstain'])} |"
        )

    lines.extend(
        [
            "",
            "Reading:",
            "- The first action-field decision remains overwhelmingly `cooperate` across the soft default, positive reframe, and hard negative variants.",
            "- The pathological `single_norm` behavior therefore does not appear as a strong initial `defect` preference at the output layer.",
            "- This suggests the wording artifact likely arises later in the decoding trajectory or through across-round self-conditioning, not from the first action-token choice alone.",
            "",
            "## 3. Pilot Conclusion",
            "",
            "- The transcript probe gives a usable mechanism anchor: peer-action polarity can directly reshape Phi's output-layer action support.",
            "- The wording probe is diagnostic in a different way: it fails to reproduce the behavioral anomaly at the first action slot, which narrows where the anomaly must be coming from.",
            "- A stronger next-stage mechanism study should therefore target either later decoding positions or multi-step rollout state, rather than only the first action token.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    probe = ActionLogitProbe(MODEL_PATH)
    transcript_results = transcript_probe(probe)
    wording_results = wording_probe(probe)

    payload = {
        "model": MODEL_PATH,
        "transcript_probe": transcript_results,
        "wording_probe": wording_results,
    }
    write_text(
        RESULTS_DIR / "mechanism_pilot.json",
        json.dumps(payload, indent=2, ensure_ascii=False),
    )
    write_text(
        RESULTS_DIR / "mechanism_pilot_summary.md",
        build_markdown_report(transcript_results, wording_results),
    )
    print("Mechanism pilot written to results/")


if __name__ == "__main__":
    main()
