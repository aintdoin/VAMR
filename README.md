# VAMR: Multi-Question Agentic Reasoning for Efficient Long-Form Video Understanding

<p align="center">
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  Runquan Gui · Hanzhu Chen · Zehao Wang · Hanxin Zhu · Xin Li · Zhibo Chen<br>
  University of Science and Technology of China
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2610.11171">Paper</a> ·
  <a href="https://arxiv.org/abs/2610.11171">arXiv</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

**VAMR** (Video Agent for Multi-Question Reasoning) coordinates multiple questions about a video through a single tool-use trajectory. The policy can retrieve evidence for several questions in one call and submit answers at different rounds. Layered memory preserves shared video context and question-specific evidence. Question-Horizon Policy Optimization (QHPO) assigns credit to the rounds that directly serve each question.

On **LVBench**, VAMR reaches **62.1% accuracy**. Compared with VideoARM, it gains **4.3 percentage points** while using **85.9% fewer reasoning rounds** and **61.4% fewer processed frames** per question.

<p align="center">
  <img src="./figures/Figure2.png" width="100%" alt="Independent agents revisit the same video for each question. VAMR shares one loop, a video story, and question-specific clues.">
</p>

## Key results

Results from [Table 1 of the paper](https://arxiv.org/pdf/2610.11171#page=7) under the same evaluation protocol. Rounds and frames are averages per question. A single round can serve several questions, so rounds per question can fall below one.

| Benchmark | Method | Accuracy (%) ↑ | Rounds/Q ↓ | Frames/Q ↓ |
| --- | --- | ---: | ---: | ---: |
| LVBench | Independent loops (SFT + PPO) | 56.4 | 4.1 | 224.0 |
| | VideoARM | 57.8 | 6.4 | 220.2 |
| | **VAMR** | **62.1** | **0.9** | **84.9** |
| Video-Holmes | Independent loops (SFT + PPO) | 53.8 | 3.1 | 138.6 |
| | VideoARM | 54.6 | 4.4 | 135.3 |
| | **VAMR** | **58.2** | **1.4** | **98.4** |
| LongVideoBench | Independent loops (SFT + PPO) | 65.1 | 4.2 | 192.4 |
| | VideoARM | 65.9 | 6.6 | 185.9 |
| | **VAMR** | **66.5** | **1.8** | **175.0** |

The independent-loop baseline uses the same backbone, tools, supervision, and training budget as VAMR. On LVBench, which averages 15 questions per video, sharing the loop improves accuracy by **5.7 points** over this baseline.

## Method

<p align="center">
  <img src="./figures/Figure1.png" width="100%" alt="The policy answers one question while requesting speech and visual evidence for others. Layered memory stores the observations, and a new question fills the open slot.">
</p>

- **Question scheduling.** The active window contains up to five questions by default. Each accepted answer frees a slot for the next question in input order.
- **Joint actions.** A single policy response can submit answers and request up to six tool calls. Each visual call can target several questions over the same time interval.
- **Layered memory.** The agent buffers new observations. When it accepts an answer, it consolidates the buffer into a shared video story and separate clues for unresolved questions.
- **Policy optimization.** Supervised fine-tuning (SFT) initializes the interaction protocol. QHPO estimates a value for each active question and aggregates the aligned question-level advantages into a single policy update signal per round.

## Installation

VAMR supports **Python 3.10–3.12**. The inference client requires PyYAML. Additional dependencies for [training](#training) and [testing](#code-and-tests) are listed below.

```bash
git clone https://github.com/aintdoin/VAMR.git
cd VAMR
python -m pip install -e .
```

## Inference

`vamr-infer` connects to an **OpenAI-compatible controller** and an **HTTP perception service**. This repository provides the agent, client adapters, and training code. You supply the two services, model weights, videos, and task files. Benchmark conversion scripts and trained checkpoints are not bundled.

### 1. Prepare the questions

Save one JSON object per video in `tasks.jsonl` at the repository root. Replace the example path with a path the perception service can read.

```json
{"video_id":"tea","video_path":"/videos/tea.mp4","duration_s":60,"questions":[{"qid":"q1","text":"Which liquid is poured first?","options":["tea","water"],"gold":"tea"},{"qid":"q2","text":"What color is the receiving cup?","options":["blue","red"],"gold":"blue"}]}
```

Use unique video IDs across rows and unique question IDs within each video. Each question needs at least two distinct options. The optional `gold` value must exactly match an option.

The CLI resolves input and output file paths relative to [the YAML configuration](./configs/inference.yaml). It sends each `video_path` unchanged to the tool service. The video itself is never uploaded by the client.

### 2. Connect the services and run

Set `controller.model` in the configuration to the name your server exposes. The default is `Qwen3.5-9B`. The following configuration assumes both services are running locally.

```bash
export VAMR_CONTROLLER_BASE_URL=http://localhost:8000/v1
export VAMR_TOOL_BASE_URL=http://localhost:8001
vamr-infer --config configs/inference.yaml
```

For authenticated services, set `VAMR_CONTROLLER_API_KEY` and `VAMR_TOOL_API_KEY` in your environment.

### 3. Read the predictions

Each row of `predictions.jsonl` contains `final_answers`, `unresolved_qids`, and round-by-round `traces`. Check `valid_rounds` and `visual_frames` for the cost of the whole video. The output also records `policy_attempts`, `format_retries`, and `service_retries`. Without gold labels, `accuracy` is `null` and `scored_questions` is zero.

<details>
<summary><strong>Controller and perception API contracts</strong></summary>

The [controller adapter](./src/vamr/inference/adapters.py) posts chat messages to `/chat/completions` under the configured controller URL. Return a single action in `choices[0].message.content`. For the example above, the first response requests evidence for both questions.

```text
<action>{"answers":[],"tool_calls":[{"tool":"qa_inspector","start_s":0,"end_s":30,"target_qids":["q1","q2"],"frame_count":30}]}</action>
```

Each tool receives a JSON POST with `video_id`, `video_path`, `call`, and `questions`. The last field lists each targeted question’s ID, text, and options. Times are in seconds.

| Tool | Endpoint | Default constraints |
| --- | --- | --- |
| `qa_inspector` | `/qa-inspector` | Supply active `target_qids` and a `frame_count` of 30, 60, 90, or 150. |
| `fine_grained_qa` | `/fine-grained-qa` | Inspect at most 30 seconds within a previously inspected interval for every target. Omit `frame_count`. |
| `asr` | `/asr` | Supply only the tool name and a time interval of at most 90 seconds. |

Both visual endpoints must return a nonempty clue for each target, with no extra IDs, and the actual positive number of processed frames.

```json
{"story":"Tea is poured into a blue cup before water is added.","per_question":{"q1":"Tea is poured first.","q2":"The cup is blue."},"processed_frames":30}
```

For speech recognition, return a nonempty transcript and zero frames, for example `{"transcript":"Tea is ready.","processed_frames":0}`. A service can report a failure with an `error` string.

The controller can then submit both answers in one action.

```text
<action>{"answers":[{"qid":"q1","option":"tea"},{"qid":"q2","option":"blue"}],"tool_calls":[]}</action>
```

The [action validator](./src/vamr/inference/protocol.py) checks active IDs, exact option strings, duplicate calls, and time bounds. A question cannot be answered and targeted for visual retrieval in the same action.

By default, the agent starts without an opening survey and allows up to `max(12, 4 × number of questions)` valid rounds per video. It stops early when all questions have answers or a retry budget runs out. Questions left unanswered appear in `unresolved_qids`.

</details>

## Training

The paper used Qwen3.5-9B as the policy, Qwen3.7-Plus for visual perception, and Qwen3-ASR-Flash for transcription. Training used disjoint video splits of CG-Bench for SFT and QHPO.

Install a compatible PyTorch build for your hardware and the [training dependencies](./pyproject.toml). The default configurations use BF16.

```bash
python -m pip install -e '.[train]'
```

### 1. Supervised fine-tuning

Prepare `sft_train.jsonl` with one policy turn per row. Each `messages` array ends with exactly one assistant message. Only that final response contributes to the loss. The following row illustrates the format.

```json
{"messages":[{"role":"user","content":"Question q2: What color is the receiving cup? Options: blue, red. Evidence: Tea is poured into a blue cup."},{"role":"assistant","content":"<action>{\"answers\":[{\"qid\":\"q2\",\"option\":\"blue\"}],\"tool_calls\":[]}</action>"}]}
```

```bash
vamr-sft --config configs/sft.yaml
```

[SFT](./configs/sft.yaml) trains a LoRA adapter from prepared examples without calling the perception service. By default it saves the adapter to `artifacts/sft/final_adapter/` and the merged policy to `artifacts/sft/merged_model/`.

### 2. Question-Horizon Policy Optimization

Prepare `qhpo_tasks.jsonl` in the inference format with a `gold` option for **every** question. Set `VAMR_TOOL_BASE_URL` as in [Inference](#inference). [QHPO](./configs/qhpo.yaml) loads the merged SFT policy locally, collects trajectories using the perception service, and saves checkpoints under `artifacts/qhpo/`.

```bash
vamr-qhpo --config configs/qhpo.yaml
```

For four GPUs, use the [Accelerate DDP configuration](./configs/accelerate-ddp.yaml) to launch the same training module.

```bash
accelerate launch --config_file configs/accelerate-ddp.yaml -m vamr.qhpo.train --config configs/qhpo.yaml
```

## Code and tests

| Directory | Contents |
| --- | --- |
| [Inference](./src/vamr/inference/) | Shared loop, layered memory, controller prompts, action validation, and HTTP clients |
| [SFT](./src/vamr/sft/) | Example validation, completion masking, and LoRA training |
| [QHPO](./src/vamr/qhpo/) | Question-level critic, round alignment, and policy updates |
| [Tests](./tests/) | Offline tests for inference, accounting, and training utilities |

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

The tests run without a GPU, model checkpoint, or video. PyTorch-specific tests skip when PyTorch is unavailable.

## Citation

```bibtex
@inproceedings{gui2027vamr,
  title     = {{VAMR}: Multi-Question Agentic Reasoning for Efficient Long-Form Video Understanding},
  author    = {Gui, Runquan and Chen, Hanzhu and Wang, Zehao and Zhu, Hanxin and Li, Xin and Chen, Zhibo},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.11171}
}
```

## License

VAMR is released under the [Apache License 2.0](./LICENSE).

## Contact

For implementation questions, please [open an issue](https://github.com/aintdoin/VAMR/issues). For questions about the paper, contact [Runquan Gui](mailto:rqgui@mail.ustc.edu.cn).
