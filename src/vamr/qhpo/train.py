"""Paper-aligned QHPO: question critic, per-question GAE, and round PPO."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import (
    InferenceConfig,
    QHPOConfig,
    config_dict,
    config_from_mapping,
    read_mapping,
)
from ..inference.adapters import HTTPToolExecutor
from ..inference.engine import VAMRAgent
from ..inference.hf_policy import HuggingFacePolicy
from ..io import load_tasks
from ..types import EpisodeResult, Task
from .core import (
    ActorSample,
    CriticExample,
    aggregate_round_advantages,
    build_critic_examples,
    compute_question_advantages,
    has_tool_failure,
)
from .modeling import (
    build_value_head,
    model_hidden_size,
    ppo_loss,
    question_hidden,
    response_logprobs,
)


def _chunks(values: Sequence[Any], size: int) -> list[list[Any]]:
    return [list(values[index:index + size]) for index in range(0, len(values), size)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_api_key(value: Mapping[str, Any]) -> str:
    direct = str(value.get("api_key") or "")
    env_name = str(value.get("api_key_env") or "")
    return direct or (os.environ.get(env_name, "") if env_name else "")


def _score_values(
    *,
    model: Any,
    value_head: Any,
    tokenizer: Any,
    examples: Sequence[CriticExample],
    device: Any,
    max_sequence_tokens: int,
) -> dict[tuple[str, int, str], float]:
    import torch

    model.eval()
    value_head.eval()
    values: dict[tuple[str, int, str], float] = {}
    with torch.no_grad():
        for example in examples:
            hidden = question_hidden(
                model, tokenizer, example.prompt_ids, example.qid,
                device=device, max_sequence_tokens=max_sequence_tokens,
            )
            value = torch.sigmoid(value_head(hidden).squeeze())
            values[(example.video_id, example.round_index, example.qid)] = float(value)
    return values


def _critic_step(
    *,
    model: Any,
    value_head: Any,
    optimizer: Any,
    tokenizer: Any,
    examples: Sequence[CriticExample],
    device: Any,
    max_sequence_tokens: int,
    gradient_clip: float,
    accelerator: Any | None = None,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as functional

    if not examples:
        return {"critic_loss": 0.0, "critic_examples": 0.0}
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    value_head.train()
    loss_total = 0.0
    predicted_total = 0.0
    denominator = float(len(examples))
    for example in examples:
        hidden = question_hidden(
            model, tokenizer, example.prompt_ids, example.qid,
            device=device, max_sequence_tokens=max_sequence_tokens,
        )
        logit = value_head(hidden).squeeze()
        target = torch.tensor(float(example.target), dtype=torch.float32, device=device)
        loss = functional.binary_cross_entropy_with_logits(logit, target) / denominator
        if accelerator is None:
            loss.backward()
        else:
            accelerator.backward(loss)
        loss_total += float(loss.detach())
        predicted_total += float(torch.sigmoid(logit.detach()))
    norm = (
        torch.nn.utils.clip_grad_norm_(value_head.parameters(), gradient_clip)
        if accelerator is None
        else accelerator.clip_grad_norm_(value_head.parameters(), gradient_clip)
    )
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("critic gradient norm is not finite")
    optimizer.step()
    return {
        "critic_loss": loss_total,
        "critic_examples": denominator,
        "critic_value_mean": predicted_total / denominator,
        "critic_grad_norm": float(norm),
    }


def _freeze_reference_logprobs(
    *,
    model: Any,
    samples: Sequence[ActorSample],
    device: Any,
) -> list[ActorSample]:
    import torch

    context = (
        model.disable_adapter()
        if hasattr(model, "disable_adapter")
        else contextlib.nullcontext()
    )
    frozen: list[ActorSample] = []
    model.eval()
    with context, torch.no_grad():
        for sample in samples:
            decision = sample.trace.decision
            values = response_logprobs(
                model, decision.prompt_ids, decision.response_ids, device=device,
            )
            frozen.append(replace(
                sample,
                reference_logprobs=tuple(float(value) for value in values.tolist()),
            ))
    return frozen


def _actor_step(
    *,
    model: Any,
    optimizer: Any,
    samples: Sequence[ActorSample],
    device: Any,
    clip_ratio: float,
    kl_coefficient: float,
    gradient_clip: float,
    accelerator: Any | None = None,
) -> dict[str, float]:
    import torch

    if not samples:
        return {"actor_loss": 0.0, "actor_samples": 0.0}
    optimizer.zero_grad(set_to_none=True)
    model.train()
    totals = {"actor_loss": 0.0, "kl": 0.0, "ratio": 0.0, "clip_fraction": 0.0}
    denominator = float(len(samples))
    for sample in samples:
        decision = sample.trace.decision
        new = response_logprobs(
            model, decision.prompt_ids, decision.response_ids, device=device,
        )
        old = torch.tensor(decision.old_logprobs, dtype=torch.float32, device=device)
        reference = torch.tensor(
            sample.reference_logprobs, dtype=torch.float32, device=device,
        )
        if len(new) != len(old) or len(new) != len(reference):
            raise RuntimeError("rollout, current, and reference logprobs are misaligned")
        loss, metrics = ppo_loss(
            new, old, reference,
            advantage=sample.advantage,
            clip_ratio=clip_ratio,
            kl_coefficient=kl_coefficient,
        )
        if accelerator is None:
            (loss / denominator).backward()
        else:
            accelerator.backward(loss / denominator)
        for key in totals:
            totals[key] += metrics[key] / denominator
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    norm = (
        torch.nn.utils.clip_grad_norm_(trainable, gradient_clip)
        if accelerator is None
        else accelerator.clip_grad_norm_(trainable, gradient_clip)
    )
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("actor gradient norm is not finite")
    optimizer.step()
    return {
        **totals,
        "actor_samples": denominator,
        "actor_grad_norm": float(norm),
    }


def _sum_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = {key for row in rows for key in row}
    return {
        key: sum(float(row.get(key, 0.0)) for row in rows) / len(rows)
        for key in keys
    }


def _save_checkpoint(
    *,
    model: Any,
    tokenizer: Any,
    value_head: Any,
    actor_optimizer: Any,
    critic_optimizer: Any,
    output: Path,
    update: int,
    state: Mapping[str, Any],
    accelerator: Any | None = None,
) -> Path:
    import torch

    checkpoint = output / f"checkpoint-update-{update}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    save_model = model if accelerator is None else accelerator.unwrap_model(model)
    save_model.save_pretrained(str(checkpoint / "actor_adapter"))
    tokenizer.save_pretrained(str(checkpoint / "actor_adapter"))
    torch.save(value_head.state_dict(), checkpoint / "critic.pt")
    torch.save(actor_optimizer.state_dict(), checkpoint / "actor_optimizer.pt")
    torch.save(critic_optimizer.state_dict(), checkpoint / "critic_optimizer.pt")
    (checkpoint / "state.json").write_text(
        json.dumps(dict(state), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "latest_checkpoint.txt").write_text(
        str(checkpoint.resolve()) + "\n", encoding="utf-8",
    )
    return checkpoint


def _load_checkpoint(
    *,
    checkpoint: Path,
    value_head: Any,
    actor_optimizer: Any,
    critic_optimizer: Any,
    device: Any,
) -> dict[str, Any]:
    import torch

    state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
    value_head.load_state_dict(
        torch.load(checkpoint / "critic.pt", map_location=device, weights_only=True)
    )
    actor_optimizer.load_state_dict(torch.load(
        checkpoint / "actor_optimizer.pt", map_location=device, weights_only=True,
    ))
    critic_optimizer.load_state_dict(torch.load(
        checkpoint / "critic_optimizer.pt", map_location=device, weights_only=True,
    ))
    return state


def _select_rank_rows(values: Sequence[Any], *, rank: int, world_size: int) -> list[Any]:
    return list(values[rank::world_size])


def _gather_objects(accelerator: Any, value: Any) -> list[Any]:
    from accelerate.utils import gather_object

    gathered = gather_object(value)
    return gathered if isinstance(gathered, list) else [gathered]


def run(
    config: QHPOConfig,
    inference: InferenceConfig,
    tools_config: Mapping[str, Any],
) -> Path:
    config.validate()
    inference.validate()
    try:
        import torch
        from accelerate import Accelerator
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "QHPO requires the vamr[train] dependencies: torch, transformers, and peft"
        ) from exc

    accelerator = Accelerator(
        mixed_precision="bf16" if config.bf16 else "no",
        gradient_accumulation_steps=config.gradient_accumulation_steps,
    )
    if accelerator.num_processes > config.trajectories_per_update:
        raise RuntimeError(
            "QHPO trajectories_per_update must be at least the distributed world size"
        )
    if accelerator.num_processes > config.minibatch_videos:
        raise RuntimeError(
            "QHPO minibatch_videos must be at least the distributed world size"
        )
    random.seed(config.seed + accelerator.process_index)
    torch.manual_seed(config.seed + accelerator.process_index)
    tasks_path = Path(config.train_tasks_jsonl).resolve()
    tasks = load_tasks(tasks_path, require_gold=True)
    output = Path(config.output_dir).resolve()
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    resume = (
        Path(config.resume_from_checkpoint).resolve()
        if config.resume_from_checkpoint else None
    )
    if accelerator.is_main_process and resume is None and any(output.iterdir()):
        raise RuntimeError(f"QHPO output directory must be empty: {output}")
    if resume is not None and (
        not resume.is_dir()
        or resume.parent != output
        or not resume.name.startswith("checkpoint-update-")
    ):
        raise RuntimeError("resume checkpoint must be a checkpoint inside output_dir")

    accelerator.wait_for_everyone()
    device = accelerator.device
    dtype = torch.bfloat16 if config.bf16 and device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        str(resume / "actor_adapter") if resume else config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype,
        attn_implementation=config.attention_implementation,
    )
    if config.gradient_checkpointing:
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    if resume:
        from peft import PeftModel
        actor = PeftModel.from_pretrained(
            base, str(resume / "actor_adapter"), is_trainable=True,
        )
    else:
        actor = get_peft_model(base, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules="all-linear",
            bias="none",
        ))
    actor_optimizer = torch.optim.AdamW(
        [parameter for parameter in actor.parameters() if parameter.requires_grad],
        lr=config.actor_learning_rate,
    )
    value_head = build_value_head(model_hidden_size(actor))
    critic_optimizer = torch.optim.AdamW(
        value_head.parameters(), lr=config.critic_learning_rate,
    )
    actor, value_head, actor_optimizer, critic_optimizer = accelerator.prepare(
        actor, value_head, actor_optimizer, critic_optimizer,
    )
    policy_model = accelerator.unwrap_model(actor)
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        raise RuntimeError(
            "DeepSpeed ZeRO is not compatible with the current on-policy generate loop; "
            "use distributed_backend=ddp"
        )
    policy = HuggingFacePolicy(
        policy_model, tokenizer,
        max_sequence_tokens=config.max_sequence_tokens,
        max_response_tokens=config.max_response_tokens,
    )
    tools = HTTPToolExecutor(
        base_url=str(tools_config["base_url"]),
        api_key=_tool_api_key(tools_config),
        timeout_s=float(tools_config.get("timeout_s", 900.0)),
        max_retries=int(tools_config.get("max_retries", 3)),
        retry_initial_delay_s=float(tools_config.get("retry_initial_delay_s", 1.0)),
        retry_max_delay_s=float(tools_config.get("retry_max_delay_s", 8.0)),
    )
    agent = VAMRAgent(policy, tools, inference)

    manifest = {
        "schema_version": "vamr_qhpo_v1",
        "algorithm": "question_critic_gae_round_aligned_full_response_ppo",
        "reward": "final_policy_answer_correctness",
        "critic_target": "direct_terminal_question_reward",
        "attribution": "validated_and_successfully_executed_actions",
        "asr_attribution": "all_active_questions",
        "unresolved_policy": "zero_reward_without_an_extra_round",
        "qhpo": config_dict(config),
        "inference": config_dict(inference),
        "tasks_jsonl": str(tasks_path),
        "tasks_jsonl_sha256": _sha256(tasks_path),
    }
    manifest_path = output / "run_manifest.json"
    if accelerator.is_main_process and resume is None:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    metrics_path = output / "metrics.jsonl"
    if resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("tasks_jsonl_sha256") != manifest["tasks_jsonl_sha256"]:
            raise RuntimeError("resume task data does not match the original run")
        comparable_config = {
            key: value for key, value in manifest["qhpo"].items()
            if key != "resume_from_checkpoint"
        }
        previous_config = {
            key: value for key, value in (previous.get("qhpo") or {}).items()
            if key != "resume_from_checkpoint"
        }
        if previous_config != comparable_config or previous.get("inference") != manifest["inference"]:
            raise RuntimeError("resume configuration does not match the original run")
    if resume:
        resumed_state = json.loads(
            (resume / "state.json").read_text(encoding="utf-8")
        )
        _load_checkpoint(
            checkpoint=resume, value_head=accelerator.unwrap_model(value_head),
            actor_optimizer=actor_optimizer, critic_optimizer=critic_optimizer,
            device=device,
        )
    else:
        resumed_state = {}
    update = int(resumed_state.get("update", 0))
    consumed = int(resumed_state.get("consumed_trajectories", 0))
    resume_pass = int(resumed_state.get("pass_index", 0))
    resume_offset = int(resumed_state.get("pass_offset", 0))

    for pass_index in range(config.training_passes):
        if pass_index < resume_pass:
            continue
        phase = "critic_warmup" if pass_index < config.critic_warmup_passes else "joint"
        ordered = list(tasks)
        random.Random(config.seed + pass_index).shuffle(ordered)
        start = resume_offset if pass_index == resume_pass else 0
        pass_offset = start
        for task_batch in _chunks(ordered[start:], config.trajectories_per_update):
            local_tasks = _select_rank_rows(
                task_batch, rank=accelerator.process_index,
                world_size=accelerator.num_processes,
            )
            local_results = [(task, agent.run(task)) for task in local_tasks]
            rollout_results = _gather_objects(accelerator, local_results)
            usable = [
                (task, result) for task, result in rollout_results
                if not has_tool_failure(result)
            ]
            critic_by_video = {
                result.video_id: build_critic_examples(task, result)
                for task, result in usable
            }
            critic_examples = [
                example for examples in critic_by_video.values() for example in examples
            ]
            values = _score_values(
                model=actor, value_head=value_head, tokenizer=tokenizer,
                examples=critic_examples, device=device,
                max_sequence_tokens=config.max_sequence_tokens,
            )

            actor_samples: list[ActorSample] = []
            if phase == "joint":
                maps = [
                    compute_question_advantages(
                        task, result, values,
                        gamma=config.gamma, gae_lambda=config.gae_lambda,
                    )
                    for task, result in usable
                ]
                for (_task, result), advantages in zip(usable, maps):
                    actor_samples.extend(aggregate_round_advantages(result, advantages))
                actor_samples = _freeze_reference_logprobs(
                    model=policy_model,
                    samples=actor_samples,
                    device=device,
                )

            actor_rows: list[dict[str, float]] = []
            critic_rows: list[dict[str, float]] = []
            video_groups = _chunks(
                [result.video_id for _task, result in usable],
                config.minibatch_videos,
            )
            if phase == "critic_warmup":
                for _epoch in range(config.critic_epochs):
                    for video_ids in video_groups:
                        examples = [
                            example for video_id in video_ids
                            for example in critic_by_video.get(video_id, ())
                        ]
                        critic_rows.append(_critic_step(
                            model=actor, value_head=value_head,
                            optimizer=critic_optimizer, tokenizer=tokenizer,
                            examples=examples, device=device,
                            max_sequence_tokens=config.max_sequence_tokens,
                            gradient_clip=config.gradient_clip,
                            accelerator=accelerator,
                        ))
            else:
                for epoch in range(config.ppo_epochs):
                    for video_ids in video_groups:
                        selected = [
                            sample for sample in actor_samples
                            if sample.video_id in set(video_ids)
                        ]
                        actor_rows.append(_actor_step(
                            model=actor, optimizer=actor_optimizer,
                            samples=selected, device=device,
                            clip_ratio=config.clip_ratio,
                            kl_coefficient=config.kl_coefficient,
                            gradient_clip=config.gradient_clip,
                            accelerator=accelerator,
                        ))
                        if epoch < config.critic_epochs:
                            examples = [
                                example for video_id in video_ids
                                for example in critic_by_video.get(video_id, ())
                            ]
                            critic_rows.append(_critic_step(
                                model=actor, value_head=value_head,
                                optimizer=critic_optimizer, tokenizer=tokenizer,
                                examples=examples, device=device,
                                max_sequence_tokens=config.max_sequence_tokens,
                                gradient_clip=config.gradient_clip,
                                accelerator=accelerator,
                            ))

            accelerator.wait_for_everyone()
            update += 1
            consumed += len(task_batch)
            pass_offset += len(task_batch)
            reward_values = [
                value
                for task, result in rollout_results
                for value in result.rewards(task.questions).values()
            ]
            metric = {
                "update": update,
                "pass_index": pass_index,
                "phase": phase,
                "trajectories": len(task_batch),
                "usable_trajectories": len(usable),
                "tool_failure_trajectories": len(task_batch) - len(usable),
                "questions": len(reward_values),
                "reward_mean": (
                    sum(reward_values) / len(reward_values) if reward_values else 0.0
                ),
                "unresolved_questions": sum(
                    len(result.unresolved_qids) for _task, result in rollout_results
                ),
                "actor_round_samples": len(actor_samples),
                "critic_state_question_samples": len(critic_examples),
                **_sum_metrics(actor_rows),
                **_sum_metrics(critic_rows),
            }
            checkpoint = output / f"checkpoint-update-{update}"
            if accelerator.is_main_process:
                checkpoint = _save_checkpoint(
                    model=actor, tokenizer=tokenizer,
                    value_head=accelerator.unwrap_model(value_head),
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                    output=output, update=update,
                    state={
                        "update": update,
                        "pass_index": pass_index,
                        "phase": phase,
                        "consumed_trajectories": consumed,
                        "pass_offset": pass_offset,
                    },
                    accelerator=accelerator,
                )
                metric["checkpoint"] = str(checkpoint)
                metric["world_size"] = accelerator.num_processes
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metric, ensure_ascii=False) + "\n")
                print(json.dumps(metric, ensure_ascii=False))
            accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        (output / "_TRAIN_DONE").write_text("ok\n", encoding="utf-8")
    accelerator.wait_for_everyone()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    value = read_mapping(args.config)
    config = config_from_mapping(QHPOConfig, value.get("qhpo") or {})
    inference = config_from_mapping(InferenceConfig, value.get("inference") or {})
    output = run(config, inference, value.get("tools") or {})
    print(f"QHPO artifacts: {output}")


if __name__ == "__main__":
    main()
