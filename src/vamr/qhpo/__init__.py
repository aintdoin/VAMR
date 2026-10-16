"""Question-horizon policy optimization."""

from .core import (
    ActorSample,
    CriticExample,
    aggregate_round_advantages,
    build_critic_examples,
    compute_question_advantages,
    normalize_advantages,
)

__all__ = [
    "ActorSample",
    "CriticExample",
    "aggregate_round_advantages",
    "build_critic_examples",
    "compute_question_advantages",
    "normalize_advantages",
]

