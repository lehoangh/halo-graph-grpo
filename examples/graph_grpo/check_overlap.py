"""Check that eval rows do not overlap the training rows, as the judges will.

    python check_overlap.py --train data/v2/train.jsonl --eval data/v2/dev.jsonl data/v2/test.jsonl \
        data/v2/test_long.jsonl --disjoint data/v2/test.jsonl data/v2/test_long.jsonl

For each eval file it counts rows that repeat a training row, or another row of the same file:
- the same prompt text;
- the same question (start node, relation chain, date);
- the same graph (edge for edge);
- the same graph up to renaming, by a Weisfeiler-Lehman hash over node kinds, relations and dates, so a copy with
  fresh random node and edge IDs is still caught.
It also lists the relation names, node kinds and start nodes an eval file shares with training. Files given to
--disjoint are held-out-schema splits and must share none. The exit code is 1 when any check fails.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter

from graph_task import parse_graph

WL_ROUNDS = 3


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def kind(node):
    return node.rsplit("-", 1)[0]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def structure(row):
    """Weisfeiler-Lehman hash of the graph with IDs removed, plus the question's relations and date."""
    edges = list(parse_graph(row["graph"]).values())
    nodes = {n for e in edges for n in (e[0], e[2])} | {row["start"]}
    label = {n: ("START" if n == row["start"] else kind(n)) for n in nodes}
    for _ in range(WL_ROUNDS):
        label = {n: digest([label[n],
                            sorted(json.dumps([e[1], *e[3:], "out", label[e[2]]]) for e in edges if e[0] == n),
                            sorted(json.dumps([e[1], *e[3:], "in", label[e[0]]]) for e in edges if e[2] == n)])
                 for n in nodes}
    return digest([sorted(label.values()), row["relations"], row.get("date")])


def keys(row):
    return {
        "prompt": row["prompt"].strip(),
        "question": digest([row["start"], row["relations"], row.get("date")]),
        "graph": digest(sorted(parse_graph(row["graph"]).items())),
        "structure": structure(row),
    }


def vocabulary(rows):
    relations, kinds = set(), set()
    for r in rows:
        for e in parse_graph(r["graph"]).values():
            relations.add(e[1])
            kinds.update((kind(e[0]), kind(e[2])))
    return relations, kinds, {r["start"] for r in rows}


def check(train_rows, path, rows, disjoint):
    train_keys = [keys(r) for r in train_rows]
    eval_keys = [keys(r) for r in rows]
    report, failed = {"file": path, "rows": len(rows)}, False
    for name in ("prompt", "question", "graph", "structure"):
        seen = {k[name] for k in train_keys}
        within = Counter(k[name] for k in eval_keys)
        report[f"{name}_in_train"] = sum(k[name] in seen for k in eval_keys)
        report[f"{name}_repeated_within"] = sum(c - 1 for c in within.values() if c > 1)
        failed |= bool(report[f"{name}_in_train"] or report[f"{name}_repeated_within"])
    shared = [sorted(a & b) for a, b in zip(vocabulary(train_rows), vocabulary(rows), strict=True)]
    report["shared_relations"], report["shared_node_kinds"], report["shared_start_nodes"] = shared
    if disjoint:
        failed |= any(shared)
    report["held_out_schema"] = disjoint
    report["ok"] = not failed
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, help="training JSONL files")
    p.add_argument("--eval", nargs="+", required=True, help="eval JSONL files")
    p.add_argument("--disjoint", nargs="*", default=[], help="eval files that must also share no schema with training")
    p.add_argument("--json", help="also write the report to this file")
    a = p.parse_args()
    train_rows = [r for path in a.train for r in read(path)]
    reports = [check(train_rows, path, read(path), path in a.disjoint) for path in a.eval]
    for r in reports:
        counts = {k: v for k, v in r.items() if k.endswith(("_in_train", "_within"))}
        shared = {k: (len(v) if len(v) > 5 else v) for k, v in r.items() if k.startswith("shared_")}
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['file']} ({r['rows']} rows"
              f"{', held-out schema' if r['held_out_schema'] else ''}): {counts} shared {shared}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(reports, f, indent=1)
    return 0 if all(r["ok"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
