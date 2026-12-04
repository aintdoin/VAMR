"""Generic JSONL readers; benchmark-specific conversion intentionally lives elsewhere."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .types import EpisodeResult, Task


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1,
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def load_tasks(path: str | Path, *, require_gold: bool = False) -> list[Task]:
    tasks = [Task.from_dict(row) for row in read_jsonl(path)]
    if require_gold:
        missing = [
            f"{task.video_id}:{question.qid}"
            for task in tasks
            for question in task.questions
            if question.gold is None
        ]
        if missing:
            raise ValueError(f"training tasks are missing gold answers: {missing[:5]}")
    video_ids = [task.video_id for task in tasks]
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("task JSONL contains duplicate video_id values")
    return tasks


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    temporary.replace(path)
    return path


def episode_row(task: Task, result: EpisodeResult) -> dict[str, Any]:
    scored_questions = [question for question in task.questions if question.gold is not None]
    rewards = result.rewards(scored_questions)
    return {
        **result.to_dict(),
        "rewards": rewards,
        "scored_questions": len(scored_questions),
        "accuracy": (
            sum(rewards.values()) / len(scored_questions)
            if scored_questions else None
        ),
    }
