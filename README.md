# Graph-search environmental GRPO with Halo

A multi-turn tool environment for [Halo](https://github.com/whitecircle/halo) environmental GRPO: the model explores a graph it cannot see through a `neighbors` tool and must return an answer plus the edge IDs of the path it actually observed. A deterministic grader scores the answer and the cited evidence.

- `examples/graph_grpo/` — environment, synthetic dataset generator, tests, Halo training and eval wrappers, single-GPU configs, and held-out results (Qwen3-1.7B LoRA: supported-answer 0.627 → 0.695 on unseen templates). See its [README](examples/graph_grpo/README.md).
- `examples/inkling_graph/` — CPU smoke test of the environment lifecycle against a pinned Halo revision, with tests.
- [`CREDITS.md`](CREDITS.md) — the Halo Competition partner credits behind this entry, what each one pays for, and the spend log.

Code is Apache-2.0. Halo itself is under the Halo License.
