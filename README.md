# VAMR

VAMR is a compact implementation of shared-loop multi-question video reasoning
and Question-Horizon Policy Optimization (QHPO). It is intentionally independent
from the historical `multi_q_agent` codebase.

The repository contains only:

- the VAMR inference environment and action protocol;
- completion-only LoRA supervised fine-tuning;
- paper-aligned QHPO with a question-level critic.

Dataset downloaders, benchmark converters, teacher trajectory construction,
baselines, ablations, and historical training algorithms are out of scope.

## Layout

```text
configs/                 authoritative inference, SFT, and QHPO settings
src/vamr/inference/      shared loop, layered memory, protocol, and adapters
src/vamr/sft/            prepared-JSONL validation and LoRA SFT
src/vamr/qhpo/           question critic, GAE, round alignment, and PPO
tests/                   offline contract tests
```

No module in this project imports the legacy package.

## Installation

```bash
cd VAMR
python -m pip install -e '.[train,dev]'
pytest
```

The core inference schemas and QHPO credit functions are dependency-light.
`torch`, `transformers`, and `peft` are loaded only by local-model inference or
training entrypoints.

## Inference

```bash
vamr-infer --config configs/inference.yaml
```

The canonical loop exposes at most five questions, keeps the remaining questions
in an input-ordered backlog, and permits up to six tool calls per policy round.
Answered questions terminate asynchronously and their slots are filled
immediately. The opening survey is disabled by default. When enabled, it is a
harness operation before round zero and does not become a policy or SFT action.

The loop ends when all questions have policy-submitted answers or its normal
round budget is exhausted. An unsubmitted question remains unresolved, is scored
as incorrect, and receives RL reward zero. There is no extra answer-only round
and no harness-generated answer.

### Task JSONL

Inference and QHPO consume one video per line:

```json
{"video_id":"v1","video_path":"/videos/v1.mp4","duration_s":120.0,"questions":[{"qid":"q1","text":"What happens?","options":["A","B","C","D"],"gold":"A"}]}
```

`gold` is optional for inference and required for QHPO. This is an input
contract, not a benchmark conversion format.

### Controller API

The public inference CLI uses an OpenAI-compatible `/chat/completions` endpoint.
The response must contain one action object:

```text
<think>Reasoning from public memory.</think>
<action>{"answers":[],"tool_calls":[{"tool":"qa_inspector","start_s":0,"end_s":30,"target_qids":["q1"],"frame_count":30}]}</action>
```

Malformed action components are dropped independently. The protocol then removes
inactive question identifiers, illegal answer options, duplicate requests,
out-of-range timestamps, and invalid fine-grained calls before execution.

### Tool service

`HTTPToolExecutor` delegates already validated actions to:

- `POST /qa-inspector`
- `POST /fine-grained-qa`
- `POST /asr`

Each request contains `video_id`, `video_path`, `call`, and the targeted question
texts and options. A visual response has the following minimal shape:

```json
{"story":"Shared segment summary.","per_question":{"q1":"Question-specific clue."}}
```

An ASR response uses `{"transcript":"..."}`. Either response may return an
`error` string. External services own video decoding and model-specific request
formats; VAMR owns policy state, validation, accounting, and credit assignment.

## SFT

```bash
vamr-sft --config configs/sft.yaml
```

SFT reads prepared JSONL and never constructs demonstrations. Every line contains
exactly one public policy turn whose final message is the assistant target:

```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"<think>...</think><action>...</action>"}]}
```

The tokenizer's native chat template is used. Prompt labels are set to `-100`, so
only the complete assistant reasoning and joint action receive autoregressive
loss. The default rank-64, scale-128 LoRA is saved as `final_adapter`; a merged
model is also emitted for QHPO initialization.

## QHPO

```bash
vamr-qhpo --config configs/qhpo.yaml
```

The implementation follows one fixed algorithm:

1. Each training video produces one fresh shared-loop trajectory.
2. A question receives `R_i=1` only for a correct policy-submitted final answer.
3. The question critic predicts terminal `R_i` at every active state and is
   trained directly with binary cross-entropy.
4. Sparse terminal rewards and critic values produce per-question GAE.
5. Credit is assigned after validation and execution: accepted answers serve
   their question, successful visual calls serve their explicit targets, and a
   successful ASR call serves every active question.
6. Served question advantages are averaged into one scalar for the round.
7. That scalar trains the complete generated response with clipped PPO and a KL
   penalty against the frozen merged SFT policy.

The schedule is frozen in `configs/qhpo.yaml`: 8 trajectories per update,
4-video minibatches, 3 PPO epochs, 2 critic epochs, one critic-only pass followed
by two joint passes, actor learning rate `1e-6`, and context length 40,960.
Trajectories containing an external tool failure are audited but excluded from
optimization so service outages do not become negative policy supervision.

## Verification

Offline tests cover:

- asynchronous active-window replacement;
- deterministic consolidation only after answer acceptance;
- optional survey accounting outside policy rounds;
- unresolved questions receiving reward zero;
- validation of answer, visual, fine-grained, and ASR actions;
- post-execution visual and ASR attribution;
- direct terminal critic targets, per-question GAE, and round aggregation;
- completion-only SFT masking and frozen paper hyperparameters.

Real model training and benchmark accuracy require model weights, videos, and
perception services, none of which are bundled with this source release.

