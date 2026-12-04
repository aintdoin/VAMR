from __future__ import annotations

import json
from pathlib import Path

from vamr.config import read_mapping


def test_config_paths_are_relative_to_the_config_file(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "run.json"
    path.write_text(json.dumps({
        "tasks_jsonl": "../tasks.jsonl",
        "output_jsonl": "./predictions.jsonl",
        "qhpo": {
            "model_name_or_path": "../model",
            "resume_from_checkpoint": None,
        },
        "controller": {"base_url": "${VAMR_TEST_BASE_URL}"},
    }), encoding="utf-8")

    value = read_mapping(path)

    assert value["tasks_jsonl"] == str(tmp_path / "tasks.jsonl")
    assert value["output_jsonl"] == str(config_dir / "predictions.jsonl")
    assert value["qhpo"]["model_name_or_path"] == str(tmp_path / "model")
    assert value["qhpo"]["resume_from_checkpoint"] is None
