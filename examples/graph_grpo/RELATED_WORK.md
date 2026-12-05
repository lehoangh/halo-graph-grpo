# Related work: reinforcement learning for search over graphs

A scan made on 2026-12-05 for this entry's writeup.
- **Method:** three parallel searches, then fetching each paper's arXiv or ACL page. A paper is listed only if its page
  was fetched, and a detail the page does not state is marked n.a.
- **Second check:** the ten claims marked ✓ were checked again by a separate pass that re-fetched each page.
- **Limits:** this is a scan, not a survey, so "no paper we found" means only that.

## Closest work: LLM agents trained with RL over knowledge graphs

| Paper | What it does | What matters for us |
|---|---|---|
| KG-R1: *Efficient and Transferable Agentic Knowledge Graph RAG via RL*, Lin et al. 2025, [2509.26383](https://arxiv.org/abs/2509.26383) ✓ | One agent queries a KG retrieval server over several turns, trained end to end with RL | Its four actions are 1-hop lookups, close to our `neighbors`. It proves a path of length ℓ needs at most ℓ+1 actions, the same bound as our budget of hops + 1. With Qwen2.5-3B: Hits@1 82.75 on WebQSP, 65.31 on CWQ. It swaps the KG behind the server without retraining |
| *Search-on-Graph-R1*, Sun et al. 2026, [2607.18481](https://arxiv.org/abs/2607.18481) ✓ | Llama-3.1-8B learns to search Freebase | LoRA SFT on teacher traces, then GRPO. Reward = format gate × exact match × max(0.3, 1 − 0.05·max(0, n − T_d)), where n counts tool calls: a soft efficiency factor, against our hard budget |
| *Temp-R1*, Gong et al. 2026, [2601.18296](https://arxiv.org/abs/2601.18296) ✓ | Temporal KGQA agent, reverse-curriculum RL | Supervised cold start, then GRPO. MultiTQ Hits@1 0.780, falling to 0.582 without the cold start. A warning for our RL-only plan: we report an RL-only curve and keep the base check honest |
| *TKG-Thinker*, Jiang et al. 2026, [2602.05818](https://arxiv.org/abs/2602.05818) | Multi-turn agent over temporal KGs, SFT then RL | The reward is "multi-dimensional" (details n.a.) |
| *Graph-R1*, Luo et al. 2025, [2507.21892](https://arxiv.org/abs/2507.21892) | GraphRAG over a hypergraph built from text, multi-turn GRPO | GRPO beat PPO and REINFORCE++ in their ablation. Text QA benchmarks only |
| *GraphRAG-R1*, Yu et al. 2025, [2507.23581](https://arxiv.org/abs/2507.23581) | Process-constrained RL for GraphRAG | Two shaped rewards: one against shallow retrieval, one cost-aware F1 against over-thinking |
| *GraphWalker*, Xu et al. 2026, [2603.28533](https://arxiv.org/abs/2603.28533) | Agentic KGQA trained on trajectories from constrained random walks, then light RL | The closest to our synthetic-data approach, but it uses SFT and real KGs |

## Ancestors: RL path-finding on knowledge graphs (before LLMs)

- **DeepPath**, Xiong et al. 2017, [1707.06690](https://arxiv.org/abs/1707.06690). It picks the next relation of
  a path, with rewards for accuracy, diversity and efficiency.
- **MINERVA**, Das et al. 2018, [1711.05851](https://arxiv.org/abs/1711.05851). It walks from the start entity to
  the answer and is rewarded only at the end, like us. It degrades little up to path lengths of 8 to 10 in a grid
  world. Without the path history, accuracy collapses.
- **M-Walk**, Shen et al. 2018, [1802.04394](https://arxiv.org/abs/1802.04394). It uses tree search to reach sparse
  rewards more often.
- **Lin et al. 2018**, [1808.10568](https://arxiv.org/abs/1808.10568). It adds reward shaping and "action dropout"
  against spurious paths that reach the right answer by the wrong route. Our cited edge IDs rule those paths out by
  construction.
- **TITer**, Sun et al. 2021, [2109.04101](https://arxiv.org/abs/2109.04101). It does RL forecasting on a temporal
  KG. The environment filters edges by time, and timestamps are points. In our task the agent must read
  `valid_from` and `valid_to` itself.

## RL for LLM reasoning on graph problems

- **G1**, Guo et al. 2025, [2505.18499](https://arxiv.org/abs/2505.18499) ✓. It runs GRPO on 50 synthetic
  graph-theory tasks. Its 3B model beats Qwen2.5-72B-Instruct and generalises zero-shot to unseen tasks and
  domains. This is the strongest evidence that RL without SFT on synthetic graphs transfers.
- **Zhang et al. 2025**, [2506.00845](https://arxiv.org/abs/2506.00845) ✓. Process-based rewards beat
  solution-based ones on synthetic graph data, but not on real-world tasks. That is the reason we keep an outcome
  reward.
- **NPG-Muse**, Wang et al. 2025, [2508.20373](https://arxiv.org/abs/2508.20373). It does long chain-of-thought SFT
  on NP-hard graph problems, then RL with an efficiency-aware reward.

## RL search agents and reward design

- **Search-R1**, Jin et al. 2025, [2503.09516](https://arxiv.org/abs/2503.09516) ✓. It masks retrieved tokens and
  uses an outcome reward. Halo's environmental GRPO already trains only on assistant spans: the loss uses
  `completion_mask ∩ tool_mask`, so `neighbors` output is masked.
- **R1-Searcher**, Song et al. 2025, [2503.05592](https://arxiv.org/abs/2503.05592). Outcome-based RL with no SFT
  cold start: a precedent for our setup.
- **DeepResearcher**, Zheng et al. 2025, [2504.03160](https://arxiv.org/abs/2504.03160). End-to-end RL on the live
  web. Honest "can't find it" behaviour emerged without being rewarded; we reward it directly.
- **TruthRL**, Wei et al. 2025, [2509.25760](https://arxiv.org/abs/2509.25760) ✓. A ternary reward that separates
  correct answers, hallucinations and abstentions. One example it reports: hallucination 43.5% → 19.4%.
- **CaRR / C-GRPO**, Zhang et al. 2026, [2601.06021](https://arxiv.org/abs/2601.06021) ✓. Citation-aware rubric
  rewards that require evidence chains linked to the answer beat outcome-only RL. Our citation check is the
  deterministic version of this.
- **OTC**, Wang et al. 2025 (*Acting Less is Reasoning More*), [2504.14870](https://arxiv.org/abs/2504.14870) ✓.
  Its reward peaks at the fewest tool calls, cutting calls by up to 68.3%.
- **RAGEN**, Wang et al. 2025, [2504.20073](https://arxiv.org/abs/2504.20073) ✓. It names the "Echo Trap" in
  multi-turn agent RL: reward variance falls off a cliff and gradients spike.

## What this task adds

No paper we found combines these five properties:
1. The graph is reachable only through a tool, under a per-question call budget. Others use fixed turn caps, or
   put the whole graph in the prompt.
2. Validity intervals that the agent must check itself.
3. An answer scored only when it cites the exact edge IDs it observed, forming a path that holds on the date.
4. Abstention that is rewarded, on 15% of questions that have no answer.
5. RL on fully synthetic graphs with no SFT, tested on held-out relation schemas and on longer chains (5 hops
   after training on 2 to 4).

## Ideas considered for training, and their risks

1. **Ternary training reward (TruthRL).**
   - The change: a confident wrong answer scores below an abstention. The eval grader stays as it is.
   - Why: under our binary reward, abstaining on an answerable question and answering it wrongly both score 0, so
     only the 15% of questions with no answer teach abstention.
   - Risk: over-abstaining. Watch `false_abstain` and `abstain_recall`.
   - Status: the best candidate for an ablation.
2. **Watch for groups with no gradient (RAGEN; G1's future work).**
   - `mixed_groups` in `metrics.py` measures the share of questions whose samples disagree. If it collapses during
     training, oversample the hop counts that still disagree.
3. **Soft efficiency inside the budget (SoG-R1, OTC).**
   - `calls_per_correct` already shows whether this is needed. The oracle makes one call per hop, so the budget of
     hops + 1 leaves one spare call.
   - Status: low priority.
4. **Partial credit for evidence (CaRR; Lin et al.; SAPO, [2605.29697](https://arxiv.org/abs/2605.29697)).**
   - Rejected for now. Zhang et al. 2025 found that process rewards transfer poorly to real tasks, and partial
     credit invites citing without answering.
5. **Transfer to real data (KG-R1's backend swap).**
   - Wikidata statements carry start and end time qualifiers, which are our validity intervals. A small real
     temporal test set would show usefulness beyond synthetic graphs.
   - Status: a stretch goal.
