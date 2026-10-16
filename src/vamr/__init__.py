"""VAMR: shared-loop video reasoning with question-horizon PPO."""

from .config import InferenceConfig, QHPOConfig, SFTConfig
from .types import EpisodeResult, PolicyAction, Question, Task, ToolCall, ToolName

__all__ = [
    "EpisodeResult",
    "InferenceConfig",
    "PolicyAction",
    "QHPOConfig",
    "Question",
    "SFTConfig",
    "Task",
    "ToolCall",
    "ToolName",
]

__version__ = "0.1.0"

