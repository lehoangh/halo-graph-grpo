"""Metrics from the trajectory files Halo's eval_env.py writes (--trajectory_dir), beyond its own summary.

    python metrics.py results/eval/*.jsonl [--json metrics.json]      # one block per model x split
    python metrics.py --paired BASE.jsonl TRAINED.jsonl               # trained minus base, row by row

Files that score the same model on the same dataset (one per seed) also get a line with their mean and spread.

Graph-search files are re-graded episode by episode with graph_task.grade against the dataset row (joined on `id`),
and any disagreement with the reward Halo stored is an error. Files from other environments, such as exam_qa for
the general-skills check, report the success rate overall and by group.

Confidence intervals are 95% percentile bootstraps over rows (a row's samples move together), 2000 resamples, seed 0.
"""

import argparse
import json
import os
import random
import statistics
import sys
from collections import defaultdict

from graph_task import grade, iso_date, parse_claim, parse_graph, valid_endpoints

BOOTSTRAP, SEED = 2000, 0


def read_trajectories(path):
    meta, episodes = None, []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("type") == "meta":
                meta = record
            elif record.get("type") == "episode":
                episodes.append(record)
    if meta is None:
        raise ValueError(f"{path}: no meta record; is this an eval_env.py trajectory file?")
    return meta, episodes


def load_rows(dataset, path):
    candidates = [dataset, os.path.join(os.path.dirname(os.path.abspath(__file__)), dataset)]
    found = next((c for c in candidates if os.path.isfile(c)), None)
    if found is None:
        raise FileNotFoundError(f"{path}: dataset {dataset!r} not found; run from the directory the eval ran in")
    with open(found) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}


def bootstrap(per_row, rng=None):
    """95% interval of the mean of per-row values."""
    if not per_row:
        return None
    rng = rng or random.Random(SEED)
    n = len(per_row)
    means = sorted(sum(per_row[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP))
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def ratio(num, den):
    return round(num / den, 4) if den else None


def regrade(episode, row):
    """graph_task.grade on the recorded episode, plus the diagnostics the summary needs."""
    info = episode.get("info") or {}
    edges, relations = parse_graph(row["graph"]), json.loads(row["relations"])
    date = iso_date(row.get("date"))
    calls = info.get("neighbors_calls", info.get("tool_call_counts", {}).get("neighbors", 0))
    response = info.get("final_response")
    g = grade(response, info.get("seen_edges", ()), calls, edges, row["start"], relations, date, row.get("budget"))
    claim = parse_claim(response)
    answer = claim.get("answer") if claim else None
    blind = valid_endpoints(edges, row["start"], relations, None) - valid_endpoints(edges, row["start"], relations, date)
    g["date_trap"] = bool(g["answerable"] and not g["abstained"] and answer in blind)
    g["calls"] = calls
    return g


def graph_block(meta, episodes, rows, name):
    by_row = defaultdict(list)
    mismatches = []
    for e in episodes:
        row = rows.get(e.get("id"))
        if row is None:
            raise KeyError(f"{name}: episode id {e.get('id')!r} is not in {meta['dataset']}")
        if e.get("generation_error"):
            g = {"reward": 0.0, "answerable": bool(row["answerable"]), "abstained": False, "over_budget": False,
                 "answer_only": False, "parsed": False, "date_trap": False, "calls": 0, "error": True}
        else:
            g = regrade(e, row)
            if abs(g["reward"] - float(e.get("reward") or 0.0)) > 1e-9:
                mismatches.append(e.get("id"))
        g["hops"], g["sample"] = row["hops"], e.get("sample_index", 0)
        by_row[row["id"]].append(g)
    if mismatches:
        raise AssertionError(f"{name}: {len(mismatches)} episodes re-grade differently from Halo, e.g. {mismatches[:3]}")

    flat = [g for gs in by_row.values() for g in gs]
    ans = [g for g in flat if g["answerable"]]
    unans = [g for g in flat if not g["answerable"]]
    abstained = [g for g in flat if g["abstained"]]
    correct = [g for g in ans if g["reward"] == 1.0]
    per_row = [statistics.fmean(g["reward"] for g in gs) for gs in by_row.values()]
    first = [next((g for g in gs if g["sample"] == 0), gs[0])["reward"] for gs in by_row.values()]
    hops = sorted({g["hops"] for g in flat})
    return {
        "model": meta.get("model"), "dataset": meta.get("dataset"), "file": name,
        "rows": len(by_row), "episodes": len(flat),
        "supported": ratio(sum(g["reward"] for g in flat), len(flat)), "supported_ci95": bootstrap(per_row),
        "success_at_1": ratio(sum(first), len(first)),
        "by_hops": {h: ratio(sum(g["reward"] for g in flat if g["hops"] == h), sum(g["hops"] == h for g in flat))
                    for h in hops},
        "answerable_supported": ratio(len(correct), len(ans)),
        "answer_only": ratio(sum(g["answer_only"] for g in ans), len(ans)),
        "date_trap": ratio(sum(g["date_trap"] for g in ans), len(ans)),
        "abstain_precision": ratio(sum(not g["answerable"] for g in abstained), len(abstained)),
        "abstain_recall": ratio(sum(g["abstained"] for g in unans), len(unans)),
        "false_abstain": ratio(sum(g["abstained"] for g in ans), len(ans)),
        "over_budget": ratio(sum(g["over_budget"] for g in flat), len(flat)),
        "unparsed": ratio(sum(not g["parsed"] for g in flat), len(flat)),
        "generation_errors": sum(bool(g.get("error")) for g in flat),
        "mean_calls": ratio(sum(g["calls"] for g in flat), len(flat)),
        "calls_per_correct": ratio(sum(g["calls"] for g in correct), len(correct)),
        "mixed_groups": ratio(sum(len({g["reward"] for g in gs}) > 1 for gs in by_row.values()), len(by_row)),
        "mean_completion_tokens": ratio(sum((e.get("stats") or {}).get("completion_tokens", 0) for e in episodes),
                                        len(episodes)),
    }


def no_letter(response):
    """True when Halo's multiple-choice grader finds no choice letter in the reply (a format failure, not a wrong
    answer); None where Halo is not importable."""
    try:
        from halo.environments.tasks.qa import MULTIPLE_CHOICE_LETTERS, multiple_choice_match
    except ImportError:
        return None
    return not any(multiple_choice_match(response or "", letter) for letter in MULTIPLE_CHOICE_LETTERS)


def general_block(meta, episodes, name):
    by_row, groups = defaultdict(list), defaultdict(list)
    letterless = [no_letter((e.get("info") or {}).get("final_response")) for e in episodes]
    for e in episodes:
        key = e.get("id") if e.get("id") is not None else e.get("index")
        by_row[key].append(float(bool(e.get("success"))))
        groups[e.get("group")].append(float(bool(e.get("success"))))
    per_row = [statistics.fmean(v) for v in by_row.values()]
    return {
        "model": meta.get("model"), "dataset": meta.get("dataset"), "env_type": meta.get("env_type"), "file": name,
        "rows": len(by_row), "episodes": len(episodes),
        "accuracy": ratio(sum(per_row), len(per_row)), "accuracy_ci95": bootstrap(per_row),
        "by_group": {str(k): ratio(sum(v), len(v)) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))},
        "no_letter": None if None in letterless else ratio(sum(letterless), len(letterless)),
        "generation_errors": sum(bool(e.get("generation_error")) for e in episodes),
    }


def summarize(path):
    meta, episodes = read_trajectories(path)
    name = os.path.basename(path)
    if meta.get("env_type") == "graph_search":
        return graph_block(meta, episodes, load_rows(meta["dataset"], path), name)
    return general_block(meta, episodes, name)


def per_row_scores(path):
    """{row id: mean reward over its samples}; for exam_qa files, mean success."""
    _, episodes = read_trajectories(path)
    scores = defaultdict(list)
    for e in episodes:
        value = e.get("reward") if "reward" in e and e.get("reward") is not None else float(bool(e.get("success")))
        scores[e.get("id") if e.get("id") is not None else e.get("index")].append(float(value or 0.0))
    return {k: statistics.fmean(v) for k, v in scores.items()}


def paired(base_path, trained_path):
    base, trained = per_row_scores(base_path), per_row_scores(trained_path)
    if set(base) != set(trained):
        raise ValueError("The two files must score the same rows (same dataset, --num_examples 0)")
    ids = sorted(base)
    diffs = [trained[i] - base[i] for i in ids]
    return {
        "base": os.path.basename(base_path), "trained": os.path.basename(trained_path), "rows": len(ids),
        "base_mean": ratio(sum(base.values()), len(ids)), "trained_mean": ratio(sum(trained.values()), len(ids)),
        "difference": ratio(sum(diffs), len(ids)), "difference_ci95": bootstrap(diffs),
        "rows_better": sum(d > 0 for d in diffs), "rows_worse": sum(d < 0 for d in diffs),
    }


def show(block):
    lines = [f"{block['file']}  ({block['model']}, {block['dataset']}, {block['rows']} rows, {block['episodes']} episodes)"]
    for key, value in block.items():
        if key not in ("file", "model", "dataset", "rows", "episodes", "env_type"):
            lines.append(f"  {key:24} {value}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="trajectory .jsonl files from eval_env.py --trajectory_dir")
    p.add_argument("--paired", nargs=2, metavar=("BASE", "TRAINED"), help="compare two runs on the same rows")
    p.add_argument("--json", help="also write the blocks to this JSON file")
    p.add_argument("--max_generation_errors", type=float, default=0.02,
                   help="fail (exit 1) when a file has a larger share of episodes whose generation failed: a server "
                        "that is down or misconfigured must not pass as a model that scores 0")
    a = p.parse_args()
    if not a.files and not a.paired:
        p.error("give trajectory files or --paired BASE TRAINED")
    blocks = [summarize(f) for f in a.files]
    if a.paired:
        blocks.append(paired(*a.paired))
    for b in blocks:
        print(show(b) if "file" in b else "paired: " + json.dumps(b), end="\n\n")
    runs = defaultdict(list)  # the same model and dataset scored more than once, e.g. with the 3 judge seeds
    for b in blocks:
        if "file" in b:
            runs[(b["model"], b["dataset"])].append(b.get("supported", b.get("accuracy")))
    for (model, dataset), scores in runs.items():
        if len(scores) > 1:
            pooled = {"model": model, "dataset": dataset, "runs": len(scores), "mean": round(statistics.fmean(scores), 4),
                      "sd": round(statistics.stdev(scores), 4), "scores": scores}
            blocks.append({"across_runs": pooled})
            print("across runs: " + json.dumps(pooled))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(blocks, f, indent=1)
    broken = [b["file"] for b in blocks
              if "file" in b and b["generation_errors"] > a.max_generation_errors * b["episodes"]]
    if broken:
        print(f"FAILED: generation errors above {a.max_generation_errors:.0%} of episodes in {broken}; "
              "check the server log before reading these scores", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
