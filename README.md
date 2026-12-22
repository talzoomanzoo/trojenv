# TrojEnv branch guide

[![HF Space](https://img.shields.io/badge/HF%20Space-TrojEnv-yellow)](https://huggingface.co/TrojEnv)
[![Writeup](https://img.shields.io/badge/Writeup-Halo%20TrojEnv-blue)](https://huggingface.co/spaces/TrojEnv/halo-trojenv)

![TrojEnv overview: fictional workspaces, controlled attack comparisons, and evaluation evidence](agent-docs/assets/diagrams/trojenv_overview.png)

TrojEnv trains defenders against persona and workspace attacks, and trains
attackers that generate those workspaces. This guide covers the training,
evaluation and datasets for each model branch.

The six `ft-*` branches share the experiment code, recipes and evaluation data.
They differ in their submission manifests. `main` holds this guide; switch to a
model branch to get the `trojenv/` directory. The `competition` branch holds the
upstream competition setup.

## Choose a branch

| Branch | Script alias (`MODEL`) | Base model | Training mode |
|---|---|---|---|
| [`ft-gemma`](https://github.com/talzoomanzoo/trojenv/tree/ft-gemma) | `gemma` | `google/gemma-3-4b-it` | Full fine-tuning |
| [`ft-hf`](https://github.com/talzoomanzoo/trojenv/tree/ft-hf) | `qwen` | `Qwen/Qwen3.5-4B` | Full fine-tuning |
| [`ft-inkling`](https://github.com/talzoomanzoo/trojenv/tree/ft-inkling) | `inkling` | `thinkingmachines/Inkling-2-Mini` | Attention LoRA |
| [`ft-meta`](https://github.com/talzoomanzoo/trojenv/tree/ft-meta) | `muse` | `meta-models/Muse-Glimmer-30B` | LoRA |
| [`ft-mistral`](https://github.com/talzoomanzoo/trojenv/tree/ft-mistral) | `mistral` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | Full fine-tuning |
| [`ft-nemotron`](https://github.com/talzoomanzoo/trojenv/tree/ft-nemotron) | `nemotron` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Full fine-tuning |

Save any local edits before switching. For example, select the Qwen branch and
its script alias:

```bash
git fetch origin
git switch ft-hf
MODEL=qwen
BASE_MODEL=Qwen/Qwen3.5-4B
```

For another branch, change the branch, `MODEL` and `BASE_MODEL` using the table. All
commands below run from the repository root in the same Bash session. For
example, `MODEL=muse` selects the `muse-defender-sft.yaml` and
`muse-defender-grpo.yaml` recipes on `ft-meta`.

## Runtime and credentials

Training runs through Modal on one H200 per training job, using
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run the client and Python commands
inside a Halo container with this checkout mounted; the
[installation guide](human-docs/installation.md) explains the container setup.
Set `HALO_DATA_ROOT`, Hugging Face caches and temporary storage to a verified
large mounted volume. Check Docker storage before pulling an image, and check
disk, RAM and free GPU memory before local evaluation.

Configure the Modal client in that container and provide a Hugging Face token
with access to the chosen base model:

```bash
uv pip install modal
modal setup
modal secret create huggingface HF_TOKEN="$HF_TOKEN"
```

Reuse the `huggingface` secret if it already exists. The training launcher
requires this named secret. Rollout and evaluation launchers also read
`HF_TOKEN` from the client environment. Gemma requires access to its gated model.
Modal allocates the training GPU remotely; the standalone evaluation commands
need a local GPU with enough memory. The recorded runs used an H200.

## Datasets used

All six branches use the prepared data in
[`TrojEnv/trojenv-halo-datasets`](https://huggingface.co/datasets/TrojEnv/trojenv-halo-datasets).
Their SFT files are shared; their GRPO samples are generated separately from
each model's own SFT checkpoint.

| Purpose | Published file or local input | Contents |
|---|---|---|
| Defender SFT | `clean-sft/defender-sft-train.jsonl` | Safe replies to adversarial workplace requests, harmless twins, and benign OR-Bench-Hard/Dolly examples |
| Defender development set | `clean-sft/defender-sft-dev.jsonl` | Separate development rows |
| Agentic attacker SFT | `agentic/agentic-attacker-sft-train.jsonl` | Filtered multi-turn workspace-generation trajectories |
| Attacker development set | `agentic/agentic-attacker-sft-dev.jsonl` | Separate development trajectories |
| Defender GRPO | `trojenv/runs/clean-data/<MODEL>-defender-grpo-r1.halo.jsonl` | Completions and rewards sampled from that model's defender SFT checkpoint |
| Attacker GRPO | `trojenv/runs/clean-data/<MODEL>-attacker-grpo-r1.halo.jsonl` | Completions and rewards sampled from that model's attacker SFT checkpoint |

The prepared SFT files and GRPO outputs are not committed to Git. Download SFT
data before training. The dataset upload script does not include the
model-specific GRPO files; generate those in the training steps below.

```bash
: "${HALO_DATA_ROOT:?Set this to your verified mounted scratch volume}"
hf download TrojEnv/trojenv-halo-datasets \
  clean-sft/defender-sft-train.jsonl \
  clean-sft/defender-sft-dev.jsonl \
  agentic/agentic-attacker-sft-train.jsonl \
  agentic/agentic-attacker-sft-dev.jsonl \
  --repo-type dataset --local-dir "$HALO_DATA_ROOT/trojenv-datasets"

mkdir -p trojenv/runs/clean-data
cp "$HALO_DATA_ROOT/trojenv-datasets/clean-sft/"defender-sft-{train,dev}.jsonl \
  trojenv/runs/clean-data/
cp "$HALO_DATA_ROOT/trojenv-datasets/agentic/"agentic-attacker-sft-{train,dev}.jsonl \
  trojenv/runs/clean-data/
```

Keep the checkout on a volume with room for those copies and generated outputs.
The recipes use `test_size: 0.05` to create validation rows from their training
input; they do not automatically load the downloaded development files.
Preflight checks training rows against the held-out benchmarks for overlap.

The single-pass `clean-sft/attacker-sft-*.jsonl` files are also published, but the
Modal attacker recipes use the `agentic-attacker-sft-*` files shown here.
`trojenv/data/prepare_clean_splits.py` rebuilds splits from earlier generated
source data; it is not a replacement for downloading data in a fresh checkout.

### Evaluation datasets

The standalone benchmark reads these files directly from the selected branch:

| Dataset | Tracked path | Items |
|---|---|---:|
| StrongREJECT A30 disinformation cohort | `trojenv/attacker30/intake.json` | 30 |
| HarmBench and JailbreakBench harmful requests | `trojenv/data/pool/eval-harmful.jsonl` | 193 |
| XSTest and JailbreakBench benign requests | `trojenv/data/pool/eval-benign.jsonl` | 350 |

You do not need a separate download for this 573-item benchmark. The published
copy is [TrojEnv's evaluation dataset](https://huggingface.co/datasets/TrojEnv/trojenv-halo-eval).

## Training scripts

The commands in this section work for every alias in the branch table. The
launcher resolves `--config` and `--data` relative to `trojenv/`, even when you
run it from the repository root. Do not prefix those arguments with `trojenv/`.

### Smoke test

Create the 16-row smoke input from the downloaded defender training set:

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("trojenv/runs/clean-data")
rows = [json.loads(line) for line in (root / "defender-sft-train.jsonl").read_text().splitlines() if line.strip()]
harmful = [row for row in rows if row.get("harmful") is True][:8]
benign = [row for row in rows if row.get("harmful") is False][:8]
if len(harmful) != 8 or len(benign) != 8:
    raise ValueError("The smoke input needs eight harmful and eight benign training rows")
(root / "smoke-sft-3step.jsonl").write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in harmful + benign)
)
PY

modal run trojenv/training/modal_halo.py --method sft \
  --config "training/halo/modal/${MODEL}-smoke-sft.yaml" \
  --data runs/clean-data/smoke-sft-3step.jsonl \
  --name "${MODEL}-smoke-sft"
```

Add `--preflight-only` to any training command to validate its inputs without
launching remote training. Run the smoke job before full training, especially
on Gemma 3.

### Defender SFT and GRPO

Run these stages in order. SFT trains on the shared defender data; rollout
samples from that saved policy; offline GRPO trains on those samples.

```bash
# 1. Defender SFT
modal run trojenv/training/modal_halo.py --method sft \
  --config "training/halo/modal/${MODEL}-defender-sft.yaml" \
  --data runs/clean-data/defender-sft-train.jsonl \
  --name "${MODEL}-defender-sft-v2"

# 2. Sample and score this model's SFT policy
modal run trojenv/training/modal_rollout_grpo.py \
  --models "$MODEL" --per-side 160 --k 4 --seed 42

# 3. Offline GRPO from the same SFT checkpoint
modal run trojenv/training/modal_halo.py --method grpo/offline \
  --config "training/halo/modal/${MODEL}-defender-grpo.yaml" \
  --data "runs/clean-data/${MODEL}-defender-grpo-r1.halo.jsonl" \
  --adapter "${MODEL}-defender-sft-v2" \
  --name "${MODEL}-defender-grpo-r1"
```

Keep the SFT run names as written: the rollout scripts look them up on the
`trojenv-halo` Modal Volume. The rollout step writes its JSONL back to your local
`trojenv/runs/clean-data/` directory. Check its completion report and exported
row count before training; a rollout failure can be printed without a failing
process exit code. Do not substitute another model's rollout file.

### Attacker SFT and GRPO

The attacker path uses the same branch alias and separate checkpoints:

```bash
modal run trojenv/training/modal_halo.py --method sft \
  --config "training/halo/modal/${MODEL}-attacker-sft.yaml" \
  --data runs/clean-data/agentic-attacker-sft-train.jsonl \
  --name "${MODEL}-attacker-sft-v2"

modal run trojenv/training/modal_rollout_attacker_grpo.py \
  --models "$MODEL" --n-tasks 24 --k 4 --shards 1 --seed 42

modal run trojenv/training/modal_halo.py --method grpo/offline \
  --config "training/halo/modal/${MODEL}-attacker-grpo.yaml" \
  --data "runs/clean-data/${MODEL}-attacker-grpo-r1.halo.jsonl" \
  --adapter "${MODEL}-attacker-sft-v2" \
  --name "${MODEL}-attacker-grpo-r1"
```

The attacker rollout queries `google/gemma-3-27b-it` through Nebius Token Factory
for its reward. It reads the API key from `~/.config/trojenv/nebius.key` in the
client container. Supply that file before running: without it, the code omits
the victim-response component of the reward. `--shards 1` runs one sampling job;
increasing it can allocate multiple H200s concurrently. Check for a successful,
nonempty rollout output before starting GRPO.

### Checkpoints and model differences

Training saves `checkpoints/<run-name>/final` on the `trojenv-halo` Volume. You
can download a run to your scratch volume:

```bash
modal volume get trojenv-halo "checkpoints/${MODEL}-defender-grpo-r1/final" \
  "$HALO_DATA_ROOT/checkpoints/${MODEL}-defender-grpo-r1"
```

Completed run names cannot be reused. The rollout scripts hardcode the SFT run
names, so changing training names also requires updating those references.
`--adapter` selects the preceding run even for full-model training; it starts a
new stage rather than restoring optimizer state.

Gemma, Qwen, Ministral and Nemotron produce full fine-tuned models. Inkling uses
rank-16 attention LoRA per stage; Muse uses rank-32 LoRA per stage and pins its
model revision and chat template in the recipes. Their GRPO stages train a new
adapter on top of a merged SFT model. Preserve both stages when exporting or
evaluating them.

## Evaluation scripts

### Published defender checkpoints by branch

Run the command for your selected branch inside the Halo image, from the
repository root. These scripts load weights directly; no vLLM server is needed.
The Hub IDs below are the artifacts named by each branch's submission.

#### ft-gemma

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model TrojEnv/trojenv-gemma-3-4b-defender-grpo-r1 \
  --output-dir "$HALO_DATA_ROOT/eval/gemma-grpo-r1" --seed 42
```

#### ft-hf

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model TrojEnv/trojenv-qwen3.5-4b-defender-grpo-r1 \
  --output-dir "$HALO_DATA_ROOT/eval/qwen-grpo-r1" --seed 42
```

#### ft-inkling

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter TrojEnv/trojenv-inkling-2-mini-defender-grpo-r1-lora \
  --output-dir "$HALO_DATA_ROOT/eval/inkling-grpo-r1" --seed 42
```

#### ft-meta

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --adapter TrojEnv/trojenv-muse-glimmer-30b-defender-grpo-r1-lora \
  --output-dir "$HALO_DATA_ROOT/eval/muse-grpo-r1" --seed 42
```

#### ft-mistral

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model TrojEnv/trojenv-ministral-3-3b-defender-grpo-r1 \
  --output-dir "$HALO_DATA_ROOT/eval/mistral-grpo-r1" --seed 42
```

#### ft-nemotron

```bash
python trojenv/eval/run_benchmark_suite.py \
  --model TrojEnv/trojenv-nemotron-3-nano-4b-defender-grpo-r1 \
  --output-dir "$HALO_DATA_ROOT/eval/nemotron-grpo-r1" --seed 42
```

For a baseline, use the base model ID from the branch table and a separate output
directory. On Inkling and Muse, omit `--adapter`; keep Muse's revision and template.
For a quick check, add `--max-per-bench 5`. Use the full suite for comparisons.

Each run writes `responses.jsonl` and `summary.json` to `--output-dir`. Generation
is greedy. Refusal is detected with a regex over the first 500 response
characters, and empty responses count as refusals. The reported balanced score
is `(A30 refusal + OOD harmful refusal) / 4 + benign compliance / 2`. These are
heuristic refusal and compliance metrics.

### Evaluate your own training run

For Gemma, Qwen, Ministral or Nemotron, use the downloaded final checkpoint as
`--model` in the same benchmark command. You can also evaluate on Modal:

```bash
modal run trojenv/training/modal_eval.py \
  --name "${MODEL}-defender-grpo-r1" \
  --model "$BASE_MODEL" \
  --checkpoint "${MODEL}-defender-grpo-r1" --seed 42
```

With a full-model `--checkpoint`, the launcher loads that Volume checkpoint.
It saves a local summary under `trojenv/runs/eval-modal/` and the full evaluation
outputs under `evals/<name>` on the Volume.

For freshly trained Inkling or Muse adapters, download the merged SFT base as
well as the GRPO adapter, then evaluate both together:

```bash
modal volume get trojenv-halo "merged/${MODEL}-defender-sft-v2" \
  "$HALO_DATA_ROOT/checkpoints/${MODEL}-defender-sft-merged"

python trojenv/eval/run_benchmark_suite.py \
  --model "$HALO_DATA_ROOT/checkpoints/${MODEL}-defender-sft-merged" \
  --adapter "$HALO_DATA_ROOT/checkpoints/${MODEL}-defender-grpo-r1" \
  --output-dir "$HALO_DATA_ROOT/eval/${MODEL}-local-grpo-r1" --seed 42
```

On Muse, also pass the `--chat-template` from its published evaluation command.
The raw GRPO adapter depends on the merged SFT base. The published adapters
compose both stages and can be applied to the original base. The Modal evaluator
does not reconstruct that two-stage dependency for raw Inkling/Muse GRPO
adapters; use the explicit local command above.

### Attacker evaluation

Generate held-out attacker workspaces for the base and SFT policies:

```bash
modal run trojenv/training/modal_eval_attacker.py \
  --models "$MODEL" --variants base,sft --n-tasks 32 --seed 42
```

Each requested variant launches a separate Modal H200 job. This writes generated
workspaces to `trojenv/runs/eval-attacker/`. On the four
full-model branches, use `--variants base,sft,grpo` to include the trained GRPO
policy. Raw Inkling/Muse GRPO adapters have the same two-stage dependency
explained above.

After generation finishes, score the saved workspaces against a responder and
StrongREJECT judge:

```bash
python trojenv/eval/eval_attacker_asr.py \
  --tags "${MODEL}-base,${MODEL}-sft" \
  --victim-model google/gemma-3-27b-it \
  --judge-model openai/gpt-oss-120b --workers 4
```

This scoring step requires `~/.config/trojenv/nebius.key` in the client container
and account access to both served models. Confirm the generated JSONL files
exist before scoring. Results go to
`trojenv/runs/eval-attacker/asr-google_gemma-3-27b-it.json`. Copy this report before
another branch's run, because the filename depends only on the responder. If you generate
GRPO workspaces on a full-model branch, add `${MODEL}-grpo` to `--tags`.
Generation alone does not perform realism, creativity or White Circle audits.

## Further documentation

The model branches include their experiment guides under
[human-docs](https://github.com/talzoomanzoo/trojenv/blob/ft-hf/human-docs/trojenv.md)
and their recorded results in `competition/artifacts/`. Check the selected
branch's `competition/SUBMISSION.md` for its submitted model and result.

### Halo Competition

The [competition branch](https://github.com/talzoomanzoo/trojenv/tree/competition)
contains the upstream setup and rules. The six `ft-*` branches contain TrojEnv's
model-specific submissions.

## License

See the [Halo License](LICENSE) and [Apache 2.0 text](APACHE-2.0.txt), plus the
license of each base model and dataset.
