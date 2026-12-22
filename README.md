# Halo

Halo trains and evaluates language and multimodal models. Use a YAML recipe from
`examples/` to select the model, training method and dataset.

- [Training scripts](#training-scripts)
- [Evaluation scripts](#evaluation-scripts)
- [Datasets used](#datasets-used)

## Setup

Run the Python commands in this guide inside a Halo Docker container. You need
Docker with NVIDIA GPU support and enough free GPU memory, host RAM and disk
space for your model, dataset and checkpoints.

Before building or pulling an image, check free space on Docker's storage
filesystem. Image layers occupy multiple gigabytes independently of your dataset
and checkpoint storage:

```bash
docker info --format '{{.DockerRootDir}}'
# Inspect the filesystem containing the path printed above.
df -h /path/from/docker-info
```

From the repository root on the host, build the image for your GPU:

```bash
# B200/B300
make build-blackwell

# H100/H200: use this instead
make build-hopper
```

You can also use a published image with its matching release checkout; see
[Installation](human-docs/installation.md). Create a repo-root `.env` from
`.env.example` if you do not already have one. Set `HF_TOKEN` for gated models or
datasets and `WANDB_API_KEY` if you want Weights & Biases logging. Docker reads
this file through `--env-file`; Halo does not load it automatically.

Select and inspect a scratch volume on the host before downloading data or
launching a job:

```bash
D=$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 | awk '{print $2}')
# Stop if this finds no suitable mount; select a verified volume yourself.
: "${D:?No scratch volume found}"
findmnt -T "$D"
df -h "$D"
free -h
nvidia-smi
python3.12 scripts/profiling/nvlink_health.py
```

The filter only finds a candidate with more than 20 GB free. Check that the
actual space and memory meet your run's needs, and use healthy, unoccupied GPUs.
Then start an interactive container:

```bash
mkdir -p "$D/hf/datasets" "$D/tmp" "$D/checkpoints" "$D/eval"
export HALO_SCRATCH="$D"
export HF_HOME="$D/hf"

docker run --rm -it --gpus all --network host \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --cap-add=SYS_PTRACE --env-file .env \
  -e PYTHONPATH=/workspace \
  -e HF_HOME="$D/hf" -e HF_DATASETS_CACHE="$D/hf/datasets" \
  -e TMPDIR="$D/tmp" -e HALO_DATA_ROOT="$D" \
  -v "$PWD:/workspace" -v "$D:$D" -w /workspace \
  halo:blackwell bash
```

Use `halo:hopper` on Hopper GPUs. If Docker's default runtime rejects `--gpus`,
add `--runtime=nvidia`. For S3 datasets, supply your AWS credentials through
`.env` or mount your AWS profile directory. The container shares the host network
so evaluation can reach a model server at `localhost:8000`.

## Training scripts

Run these commands from `/workspace` inside the container. Each example writes
checkpoints to the scratch volume and disables external experiment tracking.

### Single GPU with LoRA

Fine-tune Qwen3-4B on UltraChat using `scripts/training/sft.py`:

```bash
python scripts/training/sft.py \
  examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --per_device_train_batch_size=1 \
  --per_device_eval_batch_size=1 \
  --gradient_accumulation_steps=16 \
  --output_dir="$HALO_DATA_ROOT/checkpoints/qwen3-4b-lora" \
  --report_to=none
```

The recipe trains adapters while keeping the base model frozen. Its dataset and
validation split are described in [Datasets used](#datasets-used).

### Multiple GPUs

Use `torchrun` with one process per GPU. For an eight-GPU full fine-tune:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py \
  examples/sft/qwen3/qwen3-4b-ultrachat.yaml \
  --gradient_checkpointing=true \
  --output_dir="$HALO_DATA_ROOT/checkpoints/qwen3-4b-sft" \
  --report_to=none
```

For Qwen3.5-35B-A3B with eight-way expert parallelism:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py \
  examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml \
  --output_dir="$HALO_DATA_ROOT/checkpoints/qwen3.5-35b-ep" \
  --report_to=none
```

The process count must match the recipe's parallelism requirements. Check the
[parallelism guide](human-docs/parallelism.md) before changing the GPU layout;
[multi-node launches](agent-docs/parallelism/launch-recipes.md) use one `torchrun`
command per node.

### Other training methods

Choose a compatible recipe and data format for the script you need:

| Method | Script | Recipes |
|---|---|---|
| SFT and pretraining | `scripts/training/sft.py` | `examples/sft/` |
| DPO, KTO and SMPO | `scripts/training/preference/dpo.py`, `kto.py`, `smpo.py` | `examples/preference/` |
| Online GRPO | `scripts/training/grpo/online.py` | `examples/grpo/online/` |
| Offline GRPO | `scripts/training/grpo/offline.py` | `examples/grpo/offline/` |
| Environment GRPO | `scripts/training/grpo/environmental.py` | `examples/grpo/environmental/` |
| Reward modeling | `scripts/training/reward/reward_model.py` | `examples/reward/` |
| Classification | `scripts/training/classification.py` | `examples/classification/` |
| Embeddings | `scripts/training/embedding.py` | `examples/embedding/` |
| Teacher and self-distillation | `scripts/training/distillation/teacher_distill.py`, `self_distill.py` | `examples/distillation/` |

Online and environment GRPO require a separate
[rollout server](human-docs/rollout-servers.md), plus the environment's services
where applicable. Offline GRPO requires completions with rewards already
attached. Replace placeholder dataset paths before running a template.

You can also launch through the CLI:

```bash
halo launch --list
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8 \
  --gradient_checkpointing=true \
  --output_dir="$HALO_DATA_ROOT/checkpoints/qwen3-4b-sft" \
  --report_to=none
```

`halo launch` uses `python` for one process and `torchrun` when `-n` exceeds one.
It does not infer the process count from the YAML. Add `--dry_run` to inspect the
command. Scalar overrides use `--field=value`; edit structured fields such as
`dataset` in the YAML. See [Configuration](human-docs/configuration.md).

Logs are written to `<output_dir>/log/run.log`, and saved steps appear under
`<output_dir>/checkpoint-<step>`. See [Checkpoints](human-docs/checkpoints.md) for
resume and export. The SFT recipes shown here set `save_only_model: true`; use
`--save_only_model=false` from the start if you need optimizer state for an exact
resume.

## Evaluation scripts

### Validation during training

The SFT recipes run validation through `eval_strategy` and `eval_steps`. The
UltraChat recipes reserve 1% of `train_sft` through `test_size: 0.01`; this measures
held-out training loss. You can change the interval with `--eval_steps=100`.
The training entry points always call training, so they are not standalone
evaluation commands.

### Serve a saved checkpoint

The standalone evaluation scripts query an OpenAI-compatible model server. You
can use an existing endpoint or serve your exported checkpoint with the supplied
vLLM compose file.

For the LoRA run, first merge a saved adapter inside the training container.
Replace `STEP` with a saved checkpoint number:

```bash
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$HALO_DATA_ROOT/checkpoints/qwen3-4b-lora/checkpoint-STEP" \
  --output_dir "$HALO_DATA_ROOT/checkpoints/qwen3-4b-merged"
```

A full-model checkpoint can be served directly. Sharded EP and per-node pipeline
checkpoints need the corresponding export step in the
[checkpoint guide](human-docs/checkpoints.md).

After training finishes, start the server from another host terminal at the
repository root. Set `HALO_SCRATCH` to the same verified volume used in Setup.
This command serves the merged Qwen3 model on GPU 0:

```bash
export HF_HOME="$HALO_SCRATCH/hf"
VLLM_MODEL="$HALO_SCRATCH/checkpoints/qwen3-4b-merged" \
VLLM_CUDA_DEVICES=0 VLLM_TP=1 VLLM_TOOL_PARSER=hermes \
VLLM_EXTRA_ARGS="--served-model-name halo-eval" \
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
docker compose -f docker-compose.vllm.yml up -d vllm-server

docker compose -f docker-compose.vllm.yml logs -f vllm-server
```

Wait for the server to become healthy before evaluating. Adjust the GPU count
and parser for other models using the [rollout server guide](human-docs/rollout-servers.md).
Use the training container for the evaluation commands; the server runs in its
own image.

### Question answering

Evaluate 100 MMLU test examples with the closed-book exam environment:

```bash
python scripts/environments/inference/eval_env.py \
  --env_type exam_qa \
  --dataset cais/mmlu --config all --split test \
  --prompt_field question --answer_field answer \
  --context_fields choices --group_by subject \
  --base_url http://localhost:8000/v1 --model halo-eval \
  --num_examples 100 --num_samples 1 --max_workers 4 \
  --output_path "$HALO_DATA_ROOT/eval/mmlu.json" \
  --save_trajectories "$HALO_DATA_ROOT/eval/mmlu.jsonl"
```

The `choices` column supplies the answer options. For a different endpoint,
change `--base_url` and `--model`, and supply `--api_key` if it requires one.

### Code contests

Evaluate raw Codeforces test problems with the coding environment:

```bash
python scripts/environments/inference/eval_code_contests.py \
  --adapter codeforces \
  --dataset open-r1/codeforces --config verifiable --split test \
  --base_url http://localhost:8000/v1 --model halo-eval \
  --num_examples 50 --num_samples 4 --max_workers 4 \
  --reasoning_effort none --max_tokens 24576 \
  --output_path "$HALO_DATA_ROOT/eval/codeforces.json" \
  --save_trajectories "$HALO_DATA_ROOT/eval/codeforces.jsonl"
```

Code evaluation needs working tool calling on the server and an execution
[sandbox](agent-docs/training-methods/async-grpo/environments/sandbox.md).
The command uses the non-thinking Qwen3 model served above; choose sampling and
reasoning settings appropriate to a different model. A solution succeeds only
when it passes every test in the grading pool.

Both evaluators print reward and success metrics, write per-example results to
JSON and optionally save trajectories to JSONL. `success@1` uses each example's
first sample; `success@k` counts examples solved by any of their samples. These
runs use Halo's prompts and grading protocol, so do not treat their scores as
official benchmark results. Set `--num_examples 0` to evaluate all eligible rows.

For an environment-trained policy, add `--training_config` with its environmental
GRPO YAML to reuse its environment and rollout settings. Dataset and column flags
still need to be supplied. See the
[evaluation reference](agent-docs/training-methods/async-grpo/evaluation.md) for
sampling, reporting and re-grading options.

## Datasets used

You choose the dataset in each recipe; Halo does not require one shared training
corpus. These are datasets referenced by the checked-in examples:

| Training use | Dataset specification | Example recipe |
|---|---|---|
| Text SFT | `HuggingFaceH4/ultrachat_200k@train_sft` | `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` |
| Document vision SFT | `HuggingFaceM4/Docmatix:zero-shot-exp` | `examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml` |
| OCR SFT | `HuggingFaceM4/FineVision:olmOCR-mix-0225-books` | `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` |
| DPO and SMPO | `allenai/llama-3.1-tulu-3-8b-preference-mixture` | `examples/preference/muse_glimmer/dpo-muse-glimmer-30b-tulu3-prefmix.yaml` |
| KTO | `trl-lib/kto-mix-14k` | `examples/preference/qwen3_5/kto-qwen3.5-9b-kto-mix-14k.yaml` |
| Reward modeling | `Skywork/Skywork-Reward-Preference-80K-v0.2` | `examples/reward/qwen3_5/rm-qwen3.5-9b-skywork-pref80k.yaml` |
| Classification | `yaful/MAGE` | `examples/classification/qwen3_5/clf-qwen3.5-9b-mage.yaml` |
| Embeddings | `sentence-transformers/natural-questions` | `examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml` |
| Embeddings | `sentence-transformers/gooaq:pair` | `examples/embedding/qwen3_5/embedding-qwen3.5-9b-gooaq.yaml` |
| Online GRPO | `openai/gsm8k:main@train` | `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml` |
| Math GRPO | `open-r1/DAPO-Math-17k-Processed:en` | `examples/grpo/online/qwen3/online-grpo-qwen3-8b-rlrr-math.yaml` |
| Online GRPO template | `trl-lib/DeepMath-103K` | `examples/grpo/online/rlvr-online-grpo-template.yaml` |
| Exam environment GRPO | `TIGER-Lab/WebInstruct-verified` | `examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml` |
| AIME environment GRPO | `HuggingFaceH4/aime_2024` | `examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-aime-full-ep4.yaml` |
| Teacher distillation | `allenai/tulu-3-sft-mixture` | `examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml` |
| Self-distillation | `open-r1/OpenR1-Math-220k:default` | `examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml` |

The standalone evaluation commands in this guide use:

| Evaluation | Dataset | Configuration | Split |
|---|---|---|---|
| Multiple-choice QA | `cais/mmlu` | `all` | `test` |
| Code contests | `open-r1/codeforces` | `verifiable` | `test` |

Training dataset strings use `dataset_id:configuration@split`; both suffixes are
optional. Evaluation scripts take a bare ID with separate `--config` and
`--split` flags.

The UltraChat recipe reads conversations from `messages` and creates its 1%
validation holdout from `train_sft`, leaving the official `test_sft` unused.
Select the training split explicitly when preserving a benchmark test set:
`test_size` otherwise pools existing train and test splits before splitting again.
See [Splits and combining](agent-docs/data/dataset-formats.md#splits-and-combining).

For your own data, set `dataset` to a local JSON/JSONL or Parquet file, a saved
Hugging Face dataset directory, a Hub dataset ID or an S3 URI. Local paths must be
visible inside the container. Follow the method's
[dataset format](agent-docs/data/dataset-formats.md) and
[preparation guide](agent-docs/data/dataset-preparation.md).

Offline GRPO and some environment recipes contain placeholders such as
`path/to/...` and `your-org/...`. Supply your own prepared data before launching.
Offline GRPO needs `prompt`, `completions` and `rewards`; code-contest training
uses prepared rows, while `eval_code_contests.py` reads raw benchmark rows.

## Documentation

Use the [human guide](human-docs/README.md) for configuration and operations, the
[script reference](agent-docs/reference/scripts-reference.md) for the complete
command catalog, and [Contributing](CONTRIBUTING.md) for contribution requirements.

### Halo Competition

For competition-specific setup and submission instructions, use the
[`competition` branch](https://github.com/whitecircle/halo/tree/competition).

## License

Halo is maintained by White Circle, PBC and distributed under the
[Halo License](LICENSE), which modifies [Apache 2.0](APACHE-2.0.txt) with
supplemental terms. Read those terms before using or distributing Halo.
