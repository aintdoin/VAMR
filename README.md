# VAMR

VAMR is a compact implementation of shared-loop multi-question video reasoning.
Given a long video and a set of questions about it, one agent loop keeps an
active question window, issues joint tool calls, and maintains a layered memory
that is shared by the entire question set. It is intentionally independent from
the historical `multi_q_agent` codebase.

Paper: [arXiv:2610.11171](https://arxiv.org/abs/2610.11171) (preprint).
Repository: [aintdoin/VAMR](https://github.com/aintdoin/VAMR) ·
[Issues](https://github.com/aintdoin/VAMR/issues).

## Overview

![The VAMR shared loop, joint action, and layered memory.](./figures/Figure1.png)

Existing video agents run one independent tool-use trajectory per question.
VAMR runs a single shared loop over the whole question set:

![Independent loops versus one shared loop.](./figures/Figure2.png)

The harness owns policy state, action validation, tool accounting, and credit
assignment. Video decoding and perception models are provided by external
services; VAMR talks to them over HTTP and does not bundle videos, model
weights, or benchmark conversions.

## Repository layout

```text
configs/                 inference, SFT, and QHPO settings
src/vamr/inference/      shared loop, layered memory, action protocol, HTTP adapters
src/vamr/cli/            vamr-infer entry point
src/vamr/sft/            LoRA SFT utilities
src/vamr/qhpo/           QHPO training utilities
tests/                   offline contract tests
figures/                 README figures
```

The inference schemas, loop, protocol, and HTTP adapters depend only on PyYAML.
Local-model inference and the training utilities additionally require torch,
transformers, peft, and accelerate.

## Installation

```bash
git clone https://github.com/aintdoin/VAMR.git
cd VAMR
python -m pip install -e .
```

Optional extras: `.[dev]` adds pytest for the offline tests, and `.[train]`
adds the local-model and training dependencies. Install the CUDA-enabled
PyTorch build suited to the host before the editable install if you use those
entry points.

```bash
python -m pip install -e '.[dev]'
pytest
```

## Inference

The public CLI uses an OpenAI-compatible controller and an HTTP tool service.
Both base URLs are expanded from environment variables in
`configs/inference.yaml`:

```bash
export VAMR_CONTROLLER_BASE_URL=http://localhost:8000/v1
export VAMR_CONTROLLER_API_KEY=EMPTY          # optional
export VAMR_TOOL_BASE_URL=http://localhost:8001
export VAMR_TOOL_API_KEY=EMPTY                # optional

vamr-infer --config configs/inference.yaml
```

The controller base URL is completed with `/chat/completions`; the tool base URL
is completed with `/qa-inspector`, `/fine-grained-qa`, or `/asr`. Any compatible
hosted endpoint works by setting the same variables. API keys are read from the
`*_env` names configured in `configs/inference.yaml`; `EMPTY` is a harmless
placeholder for an unauthenticated local service.

Paths in the configuration are resolved relative to the configuration file's
directory. `configs/inference.yaml` reads `tasks_jsonl: ../tasks.jsonl` and
writes `output_jsonl: ../predictions.jsonl`, so place your task file at the
repository root or edit those two entries. The repository does not ship task
data, videos, or weights.

### Task JSONL

Inference consumes one video per line:

```json
{"video_id":"v1","video_path":"/videos/v1.mp4","duration_s":120.0,"questions":[{"qid":"q1","text":"What happens?","options":["A","B","C","D"],"gold":"A"}]}
```

`gold` is optional for inference. With no gold labels the output reports
`accuracy: null` and `scored_questions: 0`; it never fabricates zero rewards.
Relative `video_path` values are resolved against the configuration directory.

### Controller API

The controller must return one action object:

```text
<think>Reasoning from public memory.</think>
<action>{"answers":[],"tool_calls":[{"tool":"qa_inspector","start_s":0,"end_s":30,"target_qids":["q1"],"frame_count":30}]}</action>
```

Malformed components are dropped independently. The protocol then removes
inactive question identifiers, illegal answer options, duplicate requests,
out-of-range timestamps, and invalid fine-grained calls before execution.

### Tool service

`HTTPToolExecutor` delegates validated actions to `POST /qa-inspector`,
`POST /fine-grained-qa`, and `POST /asr`. Each request carries `video_id`,
`video_path`, `call`, and the targeted question texts and options. A visual
response has the minimal shape:

```json
{"story":"Shared segment summary.","per_question":{"q1":"Question-specific clue."},"processed_frames":30}
```

Every successful visual response must report the actual positive integer
`processed_frames`, including fine-grained calls. An ASR response uses
`{"transcript":"...","processed_frames":0}`. Empty tool-specific content,
non-target identifiers, or invalid frame accounting are treated as service
failures; either response may also return an `error` string.

The output records `policy_attempts`, `valid_rounds`, `format_retries`, and
`service_retries` (`rounds` is an alias for `valid_rounds`). `visual_frames`
sums the service-reported frame counts of successful visual invocations.

### Loop behaviour

The canonical loop exposes at most five questions, keeps the rest in an
input-ordered backlog, and allows up to six tool calls per policy round.
Answered questions terminate asynchronously and their slots are replenished
immediately. The opening survey is disabled by default; when enabled it is a
harness operation before round zero, not a policy action.

The loop ends when every question has a policy-submitted answer or the normal
round budget is exhausted. An unsubmitted question stays unresolved. Formatting
failures and service-only failures use separate retry budgets, and a round with
an accepted answer remains valid even if another tool call in that round fails.

## Training utilities

Two optional entry points are included alongside the inference harness:

```bash
vamr-sft  --config configs/sft.yaml
vamr-qhpo --config configs/qhpo.yaml
```

`vamr-sft` runs completion-only LoRA fine-tuning over prepared JSONL;
`vamr-qhpo` runs the question-level critic and PPO training loop. Their settings
live in `configs/sft.yaml` and `configs/qhpo.yaml`, and the corresponding
packages are `src/vamr/sft/` and `src/vamr/qhpo/`. Both require the `.[train]`
extras, model weights, prepared training data, and the perception services
described above; none of these are bundled with the repository.

## Verification

`pytest` runs offline contract tests that need no GPU, model, or video: the
asynchronous active-window replacement, consolidation after answer acceptance,
survey accounting, unresolved questions, action validation, and post-execution
attribution. The remaining tests cover the training utilities, and
`tests/ddp_smoke.py` is an optional distributed check.

## Citation

```bibtex
@article{gui2026vamr,
  title={VAMR: Multi-Question Agentic Reasoning for Efficient Long-Form Video Understanding},
  author={Gui, Runquan and Chen, Hanzhu and Wang, Zehao and Zhu, Hanxin and Li, Xin and Chen, Zhibo},
  journal={arXiv preprint arXiv:2610.11171},
  year={2026}
}
```

## License

Released under the [Apache License 2.0](./LICENSE).

## Contact

For questions about the paper or code, contact [Runquan Gui](mailto:rqgui@mail.ustc.edu.cn).
