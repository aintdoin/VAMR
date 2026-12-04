"""Torch helpers for the detached question critic and full-response PPO."""

from __future__ import annotations

from typing import Any, Sequence


def build_value_head(hidden_size: int) -> Any:
    import torch

    return torch.nn.Sequential(
        torch.nn.LayerNorm(int(hidden_size), dtype=torch.float32),
        torch.nn.Linear(int(hidden_size), 1, dtype=torch.float32),
    )


def model_hidden_size(model: Any) -> int:
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None)
    value = getattr(text_config, "hidden_size", None) or getattr(
        config, "hidden_size", None,
    )
    if not value:
        raise ValueError("model configuration exposes no hidden_size")
    return int(value)


def _last_hidden(model: Any, input_ids: Any) -> Any:
    import torch

    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden = getattr(output, "hidden_states", None)
    if not hidden:
        language_output = getattr(output, "language_model_output", None)
        hidden = getattr(language_output, "hidden_states", None)
    if not hidden:
        raise RuntimeError("policy model did not return hidden states")
    return hidden[-1][0]


def question_hidden(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    qid: str,
    *,
    device: Any,
    max_sequence_tokens: int,
) -> Any:
    import torch

    suffix = tokenizer.encode(
        f"\n<critic_query><qid>{qid}</qid></critic_query>",
        add_special_tokens=False,
    )
    ids = [*prompt_ids, *(int(token) for token in suffix)]
    ids = ids[-int(max_sequence_tokens):]
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        return _last_hidden(model, tensor)[-1].float().detach()


def response_logprobs(
    model: Any,
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    *,
    device: Any,
) -> Any:
    import torch

    if not prompt_ids or not response_ids:
        raise ValueError("prompt_ids and response_ids must be non-empty")
    ids = [*prompt_ids, *response_ids]
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    output = model(
        input_ids=tensor,
        attention_mask=torch.ones_like(tensor),
        use_cache=False,
        return_dict=True,
    )
    prompt_length = len(prompt_ids)
    logits = output.logits[0, prompt_length - 1:len(ids) - 1].float()
    targets = tensor[0, prompt_length:]
    return torch.log_softmax(logits, dim=-1).gather(
        -1, targets.unsqueeze(-1),
    ).squeeze(-1)


def sequence_logprob(logprobs: Any) -> Any:
    """One PPO likelihood per generated joint response, as in the paper."""
    if getattr(logprobs, "numel", lambda: 0)() == 0:
        raise ValueError("response logprobs must be non-empty")
    return logprobs.sum()


def ppo_loss(
    new_logprobs: Any,
    old_logprobs: Any,
    reference_logprobs: Any,
    *,
    advantage: float,
    clip_ratio: float,
    kl_coefficient: float,
) -> tuple[Any, dict[str, float]]:
    import torch

    log_ratio = sequence_logprob(new_logprobs) - sequence_logprob(old_logprobs)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * float(advantage)
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * float(advantage)
    actor = -torch.minimum(unclipped, clipped)
    # Non-negative sampled estimator for KL(current || frozen SFT).
    reference_ratio_log = reference_logprobs - new_logprobs
    kl = (torch.exp(reference_ratio_log) - reference_ratio_log - 1.0).mean()
    loss = actor + float(kl_coefficient) * kl
    return loss, {
        "actor_loss": float(actor.detach()),
        "kl": float(kl.detach()),
        "ratio": float(ratio.detach()),
        "clip_fraction": float(
            ((ratio < 1.0 - clip_ratio) | (ratio > 1.0 + clip_ratio)).float()
        ),
    }
