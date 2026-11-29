# Graph-search GRPO on one 24 GB GPU (Halo, no Docker)

This is a pipeline test of Halo's environmental GRPO on synthetic graph search. The trainer and a vLLM
rollout server share one RTX 4500 Ada. It uses Qwen3 with LoRA in place of Inkling, which needs about four
large GPUs. It does not show that training improves the model.

## Files

| File | Purpose |
|---|---|
| `graph_env.py` | `GraphSearchEnvironment`: the graph for each episode lives in its context, the `neighbors` tool reads it, and the grader gives 1.0 only for an observed, continuous, correctly labelled path that ends at the answer. |
| `make_dataset.py` | Writes `data/train.jsonl` and `data/test.jsonl`. IDs are random per graph, each graph has distractor and noise edges, and some have alternate paths. Train and test use disjoint relation templates and seeds 0 and 1. |
| `test_graph_env.py` | CPU tests for the grader, the generator and split isolation. |
| `train.py` | Wraps Halo's `scripts/training/grpo/environmental.py`. It hands the environment class to the Ray actors, so Halo's source stays unedited. |
| `eval.py` | Wraps Halo's `eval_env.py` with `graph_search` registered, for base or trained evaluation. |
| `run_train.sh` | Single-GPU `torchrun` launcher. |
| `graph-grpo-qwen3-1.7b-think-1gpu.yaml` | Current config: Qwen3-1.7B, thinking on, one tool call per turn, 8 generations per prompt, 40 steps. |
| `graph-grpo-qwen3-1.7b-1gpu.yaml`, `graph-grpo-qwen3-4b-1gpu.yaml` | Earlier configs. The 4B config runs out of GPU memory during weight sync on 24 GB. |

## Environments outside this folder (under `~/.cache`)

- `halo-graph-smoke/halo-<rev>/`: Halo source at the pinned revision, fetched by `../inkling_graph/run.sh`.
- `halo-gpu-venv/`: trainer stack from Halo's `uv.lock`, on uv-managed Python 3.12. The system 3.12 has no `Python.h`, so Triton cannot compile with it.
- `halo-vllm-venv/`: vLLM 0.32.0 with Halo's `patch_vllm_source.py` applied. `verify_image.py release 0.32.0` passes. NCCL is pinned to 2.31.2 to match the trainer.
- `halo-vllm-extra/`: the runtime patches, the `ncclUniqueId` compatibility shim, `env.sh` and `serve.sh`. These recreate what `Dockerfile.vllm` and `docker-compose.vllm.yml` set up.
- `nvml-595.84/`: an NVML library and `nvidia-smi` that match the loaded kernel driver. The host's user-space 595.99 mismatches the driver, and vLLM cannot detect CUDA without a matching NVML.

## Run

```bash
# 1. Rollout server (holds about 30% of the GPU)
VLLM_GPU_UTIL=0.3 ~/.cache/halo-vllm-extra/serve.sh Qwen/Qwen3-1.7B --reasoning-parser qwen3 > /tmp/vllm.log 2>&1 &
# To evaluate a saved adapter, restart the server with:
#   --enable-lora --max-lora-rank 16 --lora-modules trained=checkpoints/<run>/checkpoint-40   and use --model trained
# 2. Train (generates data/ if missing)
bash run_train.sh graph-grpo-qwen3-1.7b-think-1gpu.yaml
# 3. Evaluate on held-out templates with the same settings as training
PYTHONPATH=$HALO_SRC:. ~/.cache/halo-gpu-venv/bin/python eval.py --training_config graph-grpo-qwen3-1.7b-think-1gpu.yaml \
  --env_type graph_search --dataset ./data/test.jsonl --context_fields graph start relations valid_endpoints \
  --base_url http://localhost:8000/v1 --model Qwen/Qwen3-1.7B --num_examples 64 --num_samples 4
```

Single-GPU settings that were required:
- `VLLM_SERVER_DEV_MODE=1` on the server. Without it, the weight-sync routes return 404.
- `NCCL_MULTI_RANK_GPU_ENABLE=1` on both sides. Without it, NCCL refuses a weight-sync group whose two ranks share one GPU.
- `CUDA_HOME` and `ninja`. FlashInfer compiles its sampler on first use.

## Results

### Before the curriculum (old generator: 1 distractor branch, hops split evenly)

Every group scored the same, so a 10-step run had zero loss and gradient. The base model solved only 1-hop questions.

### Curriculum (current `make_dataset.py` defaults)

- **Hop mix:** 75% 1-hop and 25% 2-hop.
- **Decoys:** Each hop has 2 to 5 look-alike decoy relations that lead to nodes of the right kind. Some contain the true relation's name, such as `assigned_to_backup`.
- **Size:** 1024 training rows and 128 test rows.

On the base model, 18 of 48 training groups had mixed rewards, against 1 of 32 with the old generator.

The training run used `graph-grpo-qwen3-1.7b-think-1gpu.yaml`:
- 40 steps of 2 prompts x 8 generations
- LoRA r16 on attention, learning rate 2e-5, DAPO loss
- chunked log-probs, 4 x 4 micro-batches
- 35 minutes on the RTX 4500 Ada beside the vLLM server

| Training steps | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| Mean train objective | 0.37 | 0.44 | 0.58 | 0.69 |

The held-out evaluation used `data/test.jsonl`: 128 prompts on unseen templates, 4 samples each, the same settings as
training, and one fresh server with the base model plus the step-40 adapter (`--lora-modules`).

| Model | Supported answer | 1-hop (90) | Multi-hop (38) |
|---|---|---|---|
| Qwen3-1.7B base | 0.627 | 0.881 | 0.026 |
| + GRPO LoRA, step 40 | 0.695 | 0.942 | 0.112 |

The gain is +0.068 over the 128 test prompts, with a 95% bootstrap interval of +0.039 to +0.100.
The earlier base-model run on the same test split scored 0.646, which shows the run-to-run noise.
Trajectories and summaries are in `results/`.

**Limits:**
- This is one run with one seed on a stand-in model. It is not an Inkling result.
- Multi-hop questions remain mostly unsolved.
- The test split has the same 75/25 hop mix as training.

### Inkling-2-Mini (base, inference only)

`thinkingmachines/Inkling-2-Mini` has 26B total and 3.5B active parameters, and its weights take 19 GB in NVFP4/MXFP8.
It runs on this card with the vLLM nightly (`0.34.1rc1.dev323`, torch 2.14+cu132) in `~/.cache/vllm-nightly-venv`, using
`~/.cache/halo-vllm-extra/serve-inkling-mini.sh`. The server fits only with these limits:
- `--gpu-memory-utilization 0.985`, a 4096-token context and `--max-num-batched-tokens 1024`
- no CUDA graphs, no images and no speculative decoding

That leaves a 4,724-token KV cache, enough for about one request at a time.

The held-out evaluation used the same 128 x 4 protocol, except that each turn was capped at 1024 tokens. It took about 40 minutes.

| Model | Supported answer | 1-hop | Multi-hop | Groups with mixed rewards |
|---|---|---|---|---|
| Inkling-2-Mini base | 1.000 | 1.000 | 1.000 | 0 / 128 |

This task is too easy for Inkling-2-Mini, so GRPO on it would get no learning signal. Halo 1.3.0rc2 cannot train
this model anyway. It supports `inkling2` (Small), and Mini is `inkling2_loop`. Training would also need GPU memory
beyond what the server leaves free.
