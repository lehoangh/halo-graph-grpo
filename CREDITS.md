# Partner credits

The Halo Competition partner credits behind this entry, what each one pays for in the plan, and what has been
spent. Status as of 2026-12-05. Codes, API keys, account IDs and emails are kept out of this repo on purpose.

## Credits in hand

| Provider | Credit | Used for | Spent |
|---|---|---|---|
| White Circle | $500 | Optional ablation only: an LLM-judge reward term. The main result stays judge-free | $0.0025 (onboarding demo) |
| Baseten | $103 of the expected $200 ($101 Model APIs, $2 tool calls) | A large-model ceiling row in the difficulty table | $0 |
| Meta | $100 | A cross-model row in the difficulty table | $0 |
| Mistral | $100, expires 2027-01-02 | Difficulty check on Ministral, the leading candidate for the model we train | $0 |
| Nebius Token Factory | $100 | Difficulty check and cross-model table | $0 |
| Tavily | 50,000 API credits, plus 1,000 a month on the free plan | Not needed so far: the graph task has no web search | 0 |

## Claimed, not landed yet

| Provider | Expected | Used for |
|---|---|---|
| Modal | $200, on top of the $30 a month in the free Starter plan | GRPO training: a short smoke test, then the main run |
| OpenRouter | $15 | A cheap difficulty check on Inkling-2-Small, Inkling-2-Mini, Ministral and Gemma |
| Hugging Face | Amount not stated yet | Hosting the trained adapter and the datasets |
| Baseten | The remaining $97 | As above |

Not claimed: Lovable and Firecrawl (not needed for this task), OpenAI and NVIDIA Brev (code issuance paused).

## Plan

1. Harden the task locally. No credits. **Done.**
2. Build the evaluation and check difficulty through the inference APIs. The gate: the base model's
   supported-answer rate on `test` is between 0.2 and 0.8, with mixed rewards inside groups. Evaluation tooling
   **done** (`examples/graph_grpo/evaluate.sh`); the API difficulty check is next.
3. Modal smoke test: a small model, about 5 GRPO steps.
4. The main GRPO run on Modal.
5. Publish the adapter and data to Hugging Face, and fill in the spend log below.

## Cautions

- **Meta:** while free credits are in use, Meta may use the content sent for product improvement. Send it
  synthetic graph data only.
- **White Circle:** each reward term makes one API call per completion, so check usage after a short test run.
- Spend caps are set on every account with a card on file. On the others, requests stop at the credit limit.

## Spend log

| Date | Provider | What ran | Spent |
|---|---|---|---|
| 2026-12-03 | White Circle | Onboarding demo test | $0.0025 |
