from __future__ import annotations

import math
from typing import Any

import pytest


try:
    import torch
except ImportError:
    pytestmark = pytest.mark.skip(reason="torch is not installed")
    torch = None

from vamr.qhpo.modeling import ppo_loss, response_logprobs, sequence_logprob


class TinyCausalLM(torch.nn.Module if torch is not None else object):
    def __init__(self, logits: Any) -> None:
        super().__init__()
        self.logits_parameter = torch.nn.Parameter(logits.clone())

    def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
        del input_ids, attention_mask, use_cache, return_dict
        return type("Output", (), {"logits": self.logits_parameter.unsqueeze(0)})()


def test_response_logprobs_align_with_generated_tokens() -> None:
    if torch is None:
        pytest.skip("torch is not installed")
    logits = torch.full((4, 4), -10.0)
    logits[1, 2] = 2.0
    logits[2, 3] = 3.0
    model = TinyCausalLM(logits)
    values = response_logprobs(
        model, prompt_ids=[0, 1], response_ids=[2, 3], device="cpu",
    )
    expected = torch.stack([
        torch.log_softmax(logits[1], dim=-1)[2],
        torch.log_softmax(logits[2], dim=-1)[3],
    ])
    assert torch.allclose(values, expected)


def test_sequence_logprob_is_the_complete_response_likelihood() -> None:
    if torch is None:
        pytest.skip("torch is not installed")
    values = torch.tensor([-0.2, -0.3, -0.5])
    assert sequence_logprob(values).item() == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("advantage", "new_delta", "expected_ratio", "expected_actor"),
    [
        (2.0, math.log(1.5), 1.5, -2.4),
        (-2.0, math.log(1.5), 1.5, 3.0),
    ],
)
def test_ppo_clips_one_complete_response_ratio(
    advantage: float,
    new_delta: float,
    expected_ratio: float,
    expected_actor: float,
) -> None:
    if torch is None:
        pytest.skip("torch is not installed")
    old = torch.tensor([-0.4, -0.6])
    new = old.clone()
    new[0] += new_delta
    loss, metrics = ppo_loss(
        new, old, new.detach(), advantage=advantage,
        clip_ratio=0.2, kl_coefficient=0.0,
    )
    assert metrics["ratio"] == pytest.approx(expected_ratio)
    assert metrics["actor_loss"] == pytest.approx(expected_actor)
    assert metrics["clip_fraction"] == pytest.approx(1.0)
    assert loss.item() == pytest.approx(expected_actor)


def test_ppo_loss_backpropagates_finite_gradients() -> None:
    if torch is None:
        pytest.skip("torch is not installed")
    new = torch.tensor([-0.4, -0.6], requires_grad=True)
    old = torch.tensor([-0.5, -0.6])
    reference = torch.tensor([-0.7, -0.8])
    loss, metrics = ppo_loss(
        new, old, reference, advantage=0.5,
        clip_ratio=0.2, kl_coefficient=0.02,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(new.grad).all()
    assert metrics["kl"] >= 0.0
