# Graph-search GRPO on one 24 GB GPU (Halo, no Docker)

This started as a pipeline test of Halo's environmental GRPO on synthetic graph search, with the trainer and a vLLM
rollout server sharing one RTX 4500 Ada and Qwen3 with LoRA standing in for larger models. The first task version
(`data/`, results below) was too easy for strong models: Inkling-2-Mini scored 1.000. The hardened version (`data/v2/`)
is described in the next section, and is the one to train on partner credits. How it is scored is in
[Evaluation](#evaluation-the-submissions-eval_command).

## Hardened task (v2, `data/v2/`)

Each question gives a start node, a date and a chain of relations, for example:

> As of 2024-07-10, which node is the hub of the airline of the aircraft of flight-6335? Follow these relations
> from flight-6335, in order: flown_on, registered_to, hub_at. You may call neighbors at most 4 times. If no such
> path holds on 2024-07-10, abstain.

What changed from v1, following the topic brief:

| | v1 (`data/`) | v2 (`data/v2/`) |
|---|---|---|
| Chain length | 75% 1-hop, 25% 2-hop | 2, 3 and 4 hops in equal parts; 5 hops only in `test_long` |
| Edges | relation and target | plus `valid_from` and `valid_to`; an edge holds on D when `valid_from <= D < valid_to` (null = open) |
| Distractors | look-alike relation names | at each path node, 2 to 4 edges with the *same* relation and non-overlapping dates, only one holding on the date; some boundaries within a week of it |
| Decoy branches | 1 hop deep | every out-of-date edge leads to a branch that completes the rest of the chain with edges that hold, so ignoring dates gives a confident wrong answer |
| Call budget | none (turn limit only) | hops + 1 `neighbors` calls, stated in the question; going over scores 0 and the extra call is refused |
| No-answer questions | none | 15%: at one step no edge with the next relation holds on the date; `{"answer": null, "edges": []}` scores 1 there |
| Held-out split | other templates | other schema: disjoint relation names (noise edges included), node kinds and wording |

The brief's "shortest path" item does not apply: with a fixed relation chain every valid path has the same length,
and every answer is unique.

| Split | Rows | Schema | Hops | No answer | Mean edges per graph |
|---|---|---|---|---|---|
| `train` | 2048 | train (37 chains) | 2-4 | 307 | 25 |
| `dev` | 128 | train, fresh graphs | 2-4 | 19 | 26 |
| `test` | 192 | held-out (30 chains) | 2-4 | 29 | 25 |
| `test_long` | 128 | held-out (4 chains) | 5 | 19 | 56 |

Scripted policies under the real grader (`stats.json`), to show the task cannot be solved by a shortcut:

| Policy | train | test | test_long |
|---|---|---|---|
| Follows the edge that holds on the date (oracle) | 1.000 | 1.000 | 1.000 |
| Follows the first edge with the right relation, ignoring dates | 0.090 | 0.099 | 0.102 |
| Always abstains | 0.150 | 0.151 | 0.148 |

Regenerate with `python make_dataset.py data/v2` (seeds 0 to 3, deterministic). SHA-256 of the files written on
2026-12-05: `train` dc7ee437…, `dev` 326ea8f4…, `test` 161464b8…, `test_long` ef546b9a…. The held-out splits were
regenerated that day so their noise edges use their own relation names; `train` and `dev` did not change.

Evaluating or training on v2 needs two more context fields and a longer turn limit than the v1 configs:
- `context_fields: [graph, start, relations, valid_endpoints, date, budget]`. The environment refuses a dated row
  without `date` and `budget`, so grading never silently ignores them.
- `max_turns: 8` (5-hop questions need 6 calls plus the answer). This is now the environment's default.

Freeze `graph_task.py`, `make_dataset.py` and `data/v2/` before any training run.

## Evaluation (the submission's `eval_command`)

The judges run one command on the base model and on ours, with 3 seeds, check that the training data does not
overlap the eval, and test on fresh items (competition README; `competition/submission.yaml`, section 5). Ours is
`evaluate.sh`:

```bash
export HALO_SRC=<Halo checkout on the competition branch>
export SERVE_ARGS="<the model's vLLM flags, from its Halo recipe>" TRAINING_CONFIG=<our training config>
for seed in 0 1 2; do
  bash evaluate.sh <base model> $seed                          # base
  ADAPTER=<our adapter> bash evaluate.sh <base model> $seed    # ours: only the adapter differs
done
```

It starts vLLM (with the adapter served as `trained`), runs Halo's `eval_env.py` on `test` and `test_long` with 4
samples per question and `--seed`, and writes `results/eval/<model>/seed<N>/metrics.json`. `TRAINING_CONFIG` grades
under the training run's rollout settings, `BASE_URL` uses a server that is already running, and `GENERAL=1` adds the
general-skills check. Use the same settings for the base model and ours.

Before training, the same command checks difficulty. The gate is a base `supported` rate between 0.2 and 0.8, with
`mixed_groups` well above zero. A hosted API (`BASE_URL` plus `OPENAI_API_KEY`) serves the model differently from
our server, so its number only calibrates difficulty; the base number we report comes from the server the trained
adapter is evaluated on.

`metrics.py` reads the trajectory files and re-grades every episode with `graph_task.grade`; a reward that differs
from the one Halo stored is an error.

| Metric | Meaning |
|---|---|
| `supported` | Mean reward, the headline, with a 95% bootstrap interval over questions. `by_hops` splits it by chain length |
| `answer_only` | Right end node, whether or not the cited path checks out |
| `date_trap` | Answered a node that is reached only by ignoring the dates |
| `abstain_precision`, `abstain_recall`, `false_abstain` | Abstentions that were right; no-answer questions abstained on; answerable questions abstained on |
| `over_budget`, `unparsed` | Went over the call budget; reply had no JSON |
| `calls_per_correct` | `neighbors` calls per supported answer |
| `mixed_groups` | Questions whose samples disagree, the only ones that give GRPO a gradient |

`python metrics.py --paired BASE TRAINED` gives the per-question difference with its interval, and several seeds of
one model give their mean and spread. A file in which more than 2% of generations failed makes the command exit 1,
so a server that is down never reads as a score of 0.

- **Overlap:** `check_overlap.py` compares prompts, questions (start, relations, date), graphs, and a
  Weisfeiler-Lehman hash that ignores node and edge IDs, so a renamed copy is still caught. Held-out splits must
  share no relation name, node kind or start node with training. `data/v2/overlap.json` is its report: no overlap.
- **Fresh items:** `python make_dataset.py <dir> --seed 1000 --train 0 --dev 0` writes new test splits from the
  held-out schema. That set also passes the overlap check, against training and against `data/v2` test.
- **General skills:** `prepare_general.py data/general/mmlu_pro.jsonl` writes a stratified MMLU-Pro slice (40
  questions from each of 14 categories, seed 0, pinned file hash), scored by Halo's `exam_qa` environment.
  The slice is committed: 560 rows, SHA-256 `7be8903e…`, taken from MMLU-Pro (TIGER-Lab, MIT licence) at revision
  `b189ec76`. `no_letter` counts replies in which Halo's grader finds no choice letter, so a change of answer format after
  training is not read as lost knowledge. The grader accepts "The answer is (B)", "(B)", "B." or a bare "B", but
  not "Answer: B".
- **Self-test without a GPU:** `scripted_server.py` serves fixed policies through the OpenAI chat API. Run through
  `evaluate.sh` with `BASE_URL`, they reproduce `stats.json` exactly: oracle 1.000, date-blind 0.099 / 0.102,
  never-abstain 0.865 / 0.867 and always-abstain 0.151 / 0.148 on `test` / `test_long`.

Running this path found three problems, all fixed:
- Halo loads rows with Hugging Face `datasets`, which turns the `date` column into a datetime, and grading then
  failed on most episodes. This would also have broken training. `graph_task.iso_date` converts it back.
- Halo names a trajectory file by model and loader split (`test`), so a second split written to the same folder
  replaced the first. `evaluate.sh` writes each split to its own folder.
- The held-out splits shared four noise-edge relation names with training. Each schema now has its own.

For the manifest: `result.metric` is `supported` on `test`, `baseline` and `value` are the means over the 3 seeds,
and `points` holds `test_long` and the general check.

## Files

| File | Purpose |
|---|---|
| `graph_task.py` | Task logic with no Halo import: dated edges, `valid_endpoints`, reply parsing and `grade`, which scores the cited path, the date, the call budget and abstention. |
| `graph_env.py` | `GraphSearchEnvironment`: the graph for each episode lives in its context, the `neighbors` tool reads it (with dates) and counts calls against the row's budget, and `graph_task.grade` scores the episode. Undated v1 rows grade exactly as before. |
| `make_dataset.py` | Writes the v2 splits and `stats.json`, including the scores of scripted shortcut policies. Node and edge IDs are random per graph. |
| `test_graph_env.py` | CPU tests for the grader, the generator invariants, the shortcut policies and Halo episodes. Run with `PYTHONPATH=$HALO_SRC:. python -m unittest test_graph_env`. |
| `evaluate.sh` | The submission's `eval_command`: serves a model (optionally with our adapter), scores the held-out splits and the general check, and writes `metrics.json`. |
| `metrics.py` | Re-grades every episode of Halo's trajectory files and reports the metrics below, paired base-vs-trained differences and the spread across seeds. |
| `check_overlap.py` | Train/eval overlap check: exact prompts, questions and graphs, plus a hash that ignores node and edge IDs; held-out splits must share no schema. |
| `prepare_general.py` | Writes the MMLU-Pro slice for the general-skills check (pinned file, stratified, seeded). |
| `scripted_server.py` | OpenAI-compatible server playing fixed policies, to test the whole eval path without a GPU. |
| `RELATED_WORK.md` | Literature scan (2026-12-05): RL agents over knowledge graphs, RL path-finding, graph reasoning, search-agent reward design, and what this task adds. |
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

Steps 1 to 3 are the v1 recipe on the local card. For v2, score models with `evaluate.sh`
([Evaluation](#evaluation-the-submissions-eval_command)).

Single-GPU settings that were required:
- `VLLM_SERVER_DEV_MODE=1` on the server. Without it, the weight-sync routes return 404.
- `NCCL_MULTI_RANK_GPU_ENABLE=1` on both sides. Without it, NCCL refuses a weight-sync group whose two ranks share one GPU.
- `CUDA_HOME` and `ninja`. FlashInfer compiles its sampler on first use.

## Results on v1 (`data/`)

These runs used the first generator, which git history keeps. The current grader reproduces all 1,536 stored
rewards below from their trajectories.

### v1, before the curriculum (1 distractor branch, hops split evenly)

Every group scored the same, so a 10-step run had zero loss and gradient. The base model solved only 1-hop questions.

### v1 curriculum (`data/`)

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
