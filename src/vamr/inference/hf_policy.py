"""Local Hugging Face policy used by on-policy QHPO rollouts."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..types import PolicyAction, PolicyDecision
from .protocol import parse_policy_response


class HuggingFacePolicy:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_sequence_tokens: int,
        max_response_tokens: int,
        temperature: float = 1.0,
    ) -> None:
        if temperature != 1.0:
            raise ValueError("QHPO currently requires temperature=1 for exact rollout logprobs")
        self.model = model
        self.tokenizer = tokenizer
        self.max_sequence_tokens = int(max_sequence_tokens)
        self.max_response_tokens = int(max_response_tokens)
        self.temperature = temperature

    def act(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        active_qids: Sequence[str],
    ) -> PolicyDecision:
        del active_qids
        import torch

        prompt = self.tokenizer.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True,
            return_tensors="pt",
        )
        if getattr(prompt, "ndim", 1) == 1:
            prompt = prompt.unsqueeze(0)
        keep = self.max_sequence_tokens - self.max_response_tokens
        if keep < 1:
            raise ValueError("max_sequence_tokens must exceed max_response_tokens")
        prompt = prompt[:, -keep:]
        device = next(self.model.parameters()).device
        prompt = prompt.to(device)
        self.model.eval()
        with torch.no_grad():
            generated = self.model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=self.max_response_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        response = generated.sequences[0, prompt.shape[1]:]
        response_ids = [int(token) for token in response.tolist()]
        old_logprobs = [
            float(torch.log_softmax(score[0].float(), dim=-1)[token])
            for score, token in zip(generated.scores, response_ids)
        ]
        text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        try:
            action = parse_policy_response(text)
            format_error = ""
        except (ValueError, TypeError) as exc:
            action = PolicyAction(reasoning="The generated action could not be parsed.")
            format_error = f"{type(exc).__name__}: {exc}"
        return PolicyDecision(
            action=action,
            raw_response=text,
            prompt_ids=tuple(int(token) for token in prompt[0].tolist()),
            response_ids=tuple(response_ids),
            old_logprobs=tuple(old_logprobs),
            format_error=format_error,
        )
