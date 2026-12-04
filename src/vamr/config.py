"""Small, versioned configuration objects for the three public entrypoints."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from math import isclose
from pathlib import Path
from typing import Any, Mapping, TypeVar


@dataclass(frozen=True)
class InferenceConfig:
    active_window: int = 5
    max_tool_calls: int = 6
    max_rounds_floor: int = 12
    rounds_per_question: int = 4
    opening_survey: bool = False
    survey_frames: int = 150
    visual_frame_counts: tuple[int, ...] = (30, 60, 90, 150)
    fine_grained_max_span_s: float = 30.0
    asr_max_span_s: float = 90.0
    max_format_retries: int = 3
    max_service_retries: int = 3

    def validate(self) -> "InferenceConfig":
        if self.active_window < 1:
            raise ValueError("active_window must be positive")
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        if self.max_rounds_floor < 1 or self.rounds_per_question < 1:
            raise ValueError("round budgets must be positive")
        if not self.visual_frame_counts or any(v < 1 for v in self.visual_frame_counts):
            raise ValueError("visual_frame_counts must contain positive values")
        if self.fine_grained_max_span_s <= 0 or self.asr_max_span_s <= 0:
            raise ValueError("tool span limits must be positive")
        if self.max_format_retries < 1 or self.max_service_retries < 1:
            raise ValueError("retry limits must be positive")
        return self

    def rounds_for(self, question_count: int) -> int:
        return max(self.max_rounds_floor, self.rounds_per_question * question_count)


@dataclass(frozen=True)
class SFTConfig:
    model_name_or_path: str
    train_jsonl: str
    output_dir: str
    max_sequence_tokens: int = 40960
    learning_rate: float = 5e-6
    epochs: float = 2.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    logging_steps: int = 5
    save_steps: int = 50
    bf16: bool = True
    gradient_checkpointing: bool = True
    attention_implementation: str = "sdpa"
    trust_remote_code: bool = True
    save_merged_model: bool = True

    def validate(self) -> "SFTConfig":
        if not self.model_name_or_path or not self.train_jsonl or not self.output_dir:
            raise ValueError("model_name_or_path, train_jsonl, and output_dir are required")
        if self.max_sequence_tokens < 1 or self.learning_rate <= 0:
            raise ValueError("invalid SFT sequence length or learning rate")
        if self.epochs <= 0 or self.per_device_batch_size < 1:
            raise ValueError("invalid SFT epochs or batch size")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("LoRA rank and alpha must be positive")
        if self.attention_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        return self


@dataclass(frozen=True)
class QHPOConfig:
    model_name_or_path: str
    train_tasks_jsonl: str
    output_dir: str
    trajectories_per_update: int = 8
    minibatch_videos: int = 4
    ppo_epochs: int = 3
    critic_epochs: int = 2
    training_passes: int = 3
    critic_warmup_passes: int = 1
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    kl_coefficient: float = 0.02
    actor_learning_rate: float = 1e-6
    critic_learning_rate: float = 1e-4
    max_sequence_tokens: int = 40960
    max_response_tokens: int = 4096
    lora_rank: int = 64
    lora_alpha: int = 128
    gradient_clip: float = 1.0
    normalize_advantages: bool = False
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    attention_implementation: str = "sdpa"
    distributed_backend: str = "ddp"
    gradient_accumulation_steps: int = 1
    resume_from_checkpoint: str | None = None
    trust_remote_code: bool = True

    def validate(self) -> "QHPOConfig":
        required = (self.model_name_or_path, self.train_tasks_jsonl, self.output_dir)
        if not all(required):
            raise ValueError("model_name_or_path, train_tasks_jsonl, and output_dir are required")
        if self.trajectories_per_update != 8:
            raise ValueError("paper-aligned QHPO requires 8 trajectories per update")
        if self.minibatch_videos != 4 or self.ppo_epochs != 3 or self.critic_epochs != 2:
            raise ValueError(
                "paper-aligned QHPO requires 4-video minibatches, "
                "3 PPO epochs, and 2 critic epochs"
            )
        if self.training_passes != 3 or self.critic_warmup_passes != 1:
            raise ValueError("QHPO requires one warm-up pass followed by two joint passes")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if not 0 <= self.clip_ratio < 1 or self.kl_coefficient < 0:
            raise ValueError("invalid PPO clip or KL coefficient")
        frozen_floats = {
            "gamma": (self.gamma, 1.0),
            "gae_lambda": (self.gae_lambda, 0.95),
            "clip_ratio": (self.clip_ratio, 0.2),
            "kl_coefficient": (self.kl_coefficient, 0.02),
            "actor_learning_rate": (self.actor_learning_rate, 1e-6),
            "critic_learning_rate": (self.critic_learning_rate, 1e-4),
        }
        drifted = [
            name for name, (actual, expected) in frozen_floats.items()
            if not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
        ]
        if drifted:
            raise ValueError(f"paper-aligned QHPO hyperparameters changed: {drifted}")
        if self.lora_rank != 64 or self.lora_alpha != 128:
            raise ValueError("paper-aligned actor LoRA uses rank 64 and scale 128")
        if self.max_sequence_tokens != 40960 or self.max_response_tokens != 4096:
            raise ValueError(
                "paper-aligned token budgets are 40960 context and 4096 response"
            )
        if self.normalize_advantages:
            raise ValueError("paper-aligned QHPO uses unnormalized aligned advantages")
        if self.attention_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        if self.distributed_backend != "ddp":
            raise ValueError("the public QHPO runtime currently requires distributed_backend=ddp")
        if self.gradient_accumulation_steps != 1:
            raise ValueError(
                "paper-aligned distributed QHPO steps every minibatch and requires "
                "gradient_accumulation_steps=1"
            )
        return self


ConfigT = TypeVar("ConfigT", InferenceConfig, SFTConfig, QHPOConfig)


_PATH_KEYS = {
    "tasks_jsonl",
    "output_jsonl",
    "train_jsonl",
    "train_tasks_jsonl",
    "output_dir",
    "resume_from_checkpoint",
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _resolve_paths(value: Any, *, base_dir: Path, key: str = "") -> Any:
    if isinstance(value, dict):
        return {
            item_key: _resolve_paths(item, base_dir=base_dir, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, list):
        return [_resolve_paths(item, base_dir=base_dir, key=key) for item in value]
    if not isinstance(value, str) or not value:
        return value
    is_local_model = key == "model_name_or_path" and value.startswith((".", "~"))
    if key not in _PATH_KEYS and not is_local_model:
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base_dir / path).resolve())


def read_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to read YAML configuration") from exc
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return _resolve_paths(_expand(value), base_dir=path.parent)


def config_from_mapping(cls: type[ConfigT], value: Mapping[str, Any]) -> ConfigT:
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {unknown}")
    if cls is InferenceConfig and isinstance(value.get("visual_frame_counts"), list):
        value = {**value, "visual_frame_counts": tuple(value["visual_frame_counts"])}
    return cls(**dict(value)).validate()


def config_dict(config: object) -> dict[str, Any]:
    return asdict(config)
