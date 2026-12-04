"""Run the canonical VAMR inference pipeline over generic task JSONL."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..config import InferenceConfig, config_from_mapping, read_mapping
from ..inference.adapters import HTTPToolExecutor, OpenAICompatiblePolicy
from ..inference.engine import VAMRAgent
from ..io import episode_row, load_tasks, write_jsonl


def _secret(section: dict, key: str) -> str:
    direct = str(section.get(key) or "")
    env_name = str(section.get(f"{key}_env") or "")
    return direct or (os.environ.get(env_name, "") if env_name else "")


def run(config_path: str | Path) -> Path:
    value = read_mapping(config_path)
    inference = config_from_mapping(
        InferenceConfig, value.get("inference") or {},
    )
    controller = dict(value.get("controller") or {})
    tools = dict(value.get("tools") or {})
    policy = OpenAICompatiblePolicy(
        base_url=str(controller["base_url"]),
        model=str(controller["model"]),
        api_key=_secret(controller, "api_key"),
        temperature=float(controller.get("temperature", 0.0)),
        max_tokens=int(controller.get("max_tokens", 4096)),
        timeout_s=float(controller.get("timeout_s", 600.0)),
        max_retries=int(controller.get("max_retries", 3)),
        retry_initial_delay_s=float(controller.get("retry_initial_delay_s", 1.0)),
        retry_max_delay_s=float(controller.get("retry_max_delay_s", 8.0)),
    )
    executor = HTTPToolExecutor(
        base_url=str(tools["base_url"]),
        api_key=_secret(tools, "api_key"),
        timeout_s=float(tools.get("timeout_s", 900.0)),
        max_retries=int(tools.get("max_retries", 3)),
        retry_initial_delay_s=float(tools.get("retry_initial_delay_s", 1.0)),
        retry_max_delay_s=float(tools.get("retry_max_delay_s", 8.0)),
    )
    tasks = load_tasks(str(value["tasks_jsonl"]))
    agent = VAMRAgent(policy, executor, inference)
    rows = [episode_row(task, agent.run(task)) for task in tasks]
    return write_jsonl(str(value["output_jsonl"]), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    output = run(args.config)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
