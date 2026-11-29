"""Write reproducible synthetic graph-search rows as JSONL.

    python make_dataset.py OUT_DIR [--train N --test N --one_hop_frac 0.75 --seed 0]

Curriculum: mostly 1-hop questions plus some 2-hop. Every hop has a random number (2 to 5) of look-alike
distractor edges (superseded or neighbouring relations) leading to nodes of the same kind as the right one,
so difficulty varies per question and groups of samples get mixed outcomes. Node and edge IDs are random per
row. Train and test use disjoint templates (relations and wording) and different seeds.
"""

import argparse
import json
import pathlib
import random
from dataclasses import dataclass

from graph_env import valid_endpoints


@dataclass(frozen=True)
class Template:
    relations: tuple[str, ...]  # the path, in order
    decoys: tuple[tuple[str, ...], ...]  # per hop: look-alike relations to the same kind of node
    kinds: tuple[str, ...]  # node kind at each position (len = hops + 1)
    question: str  # formatted with {start}


T = Template
TRAIN_TEMPLATES = [
    T(("assigned_to",), (("previously_assigned_to", "assigned_to_backup", "reviewed_by", "reported_by", "unassigned_from"),),
      ("ticket", "engineer"), "Who is {start} currently assigned to?"),
    T(("ships_from",), (("formerly_ships_from", "ships_from_backup", "returns_to", "billed_at", "ships_from_requested"),),
      ("order", "depot"), "Which depot does {start} ship from?"),
    T(("supplier",), (("former_supplier", "supplier_candidate", "competitor", "distributor", "supplier_of_parent"),),
      ("product", "vendor"), "Who is the current supplier of {start}?"),
    T(("owned_by",), (("previously_owned_by", "owned_by_parent_team", "consulted_by", "backup_owner", "used_by"),),
      ("service", "team"), "Which team owns {start}?"),
    T(("maintained_by",), (("previous_maintainer", "maintained_by_until_2023", "contributor", "reviewer", "author"),),
      ("library", "person"), "Who maintains {start}?"),
    T(("replacement", "stocked_at"),
      (("original", "compatible_with", "superseded_by_replacement"), ("formerly_stocked_at", "ordered_from", "returned_to")),
      ("order", "part", "depot"), "Which depot stocks the replacement part for {start}?"),
    T(("supplier", "located_in"),
      (("former_supplier", "distributor", "competitor"), ("headquartered_in_formerly", "ships_to", "registered_in")),
      ("product", "vendor", "city"), "In which city is the current supplier of {start} located?"),
]
TEST_TEMPLATES = [
    T(("attending_physician",), (("former_physician", "attending_physician_previously", "referring_physician", "consulting_physician", "nurse"),),
      ("patient", "doctor"), "Who is the attending physician of {start}?"),
    T(("operated_by",), (("marketed_by", "former_operator", "operated_by_until_2024", "codeshare_partner", "leased_from"),),
      ("flight", "airline"), "Which airline operates {start}?"),
    T(("default_branch",), (("previous_default_branch", "default_branch_proposed", "stale_branch", "release_branch", "fork_of"),),
      ("repo", "branch"), "What is the default branch of {start}?"),
    T(("manager", "works_at"),
      (("former_manager", "mentor", "skip_manager"), ("formerly_works_at", "visits", "registered_at")),
      ("employee", "person", "office"), "At which office does the current manager of {start} work?"),
    T(("successor", "hosted_on"),
      (("predecessor", "fork", "related_release"), ("formerly_hosted_on", "mirrored_on", "tested_on")),
      ("release", "release", "host"), "Which host runs the successor of {start}?"),
]
NOISE_RELATIONS = ("mentions", "related_to", "tagged", "created_by")


def make_graph(rng, template):
    used, edges = set(), {}

    def node(kind):
        while (n := f"{kind}-{rng.randrange(16**4):04x}") in used:
            pass
        used.add(n)
        return n

    def edge(source, relation, target):
        while (e := f"e{rng.randrange(10**4):04d}") in edges:
            pass
        edges[e] = [source, relation, target]

    kinds, relations = template.kinds, template.relations
    path = [node(k) for k in kinds]
    for hop, relation in enumerate(relations):
        edge(path[hop], relation, path[hop + 1])
        # Look-alike decoys from this hop's node to fresh nodes of the right kind.
        for decoy in rng.sample(template.decoys[hop], rng.randint(2, len(template.decoys[hop]))):
            wrong = node(kinds[hop + 1])
            edge(path[hop], decoy, wrong)
            if hop + 1 < len(relations):  # a decoy branch continues with the real next relation
                edge(wrong, relations[hop + 1], node(kinds[hop + 2]))
    # Noise between existing nodes. Noise labels are never path relations, so answers stay unique per path.
    nodes = sorted(used)
    for _ in range(rng.randint(1, 4)):
        edge(rng.choice(nodes), rng.choice(NOISE_RELATIONS), rng.choice(nodes))
    items = list(edges.items())
    rng.shuffle(items)
    edges = dict(items)
    start, hops = path[0], len(relations)
    prompt = f"{template.question.format(start=start)} Start at node {start}. Cite the {hops} edge(s) of your path."
    endpoints = sorted(valid_endpoints({k: tuple(v) for k, v in edges.items()}, start, relations))
    return {
        "prompt": prompt,
        "answer": endpoints[0],
        "valid_endpoints": json.dumps(endpoints),
        "graph": json.dumps(edges),
        "start": start,
        "relations": json.dumps(list(relations)),
        "hops": hops,
    }


def make_split(rng, templates, n, one_hop_frac):
    one = [t for t in templates if len(t.relations) == 1]
    multi = [t for t in templates if len(t.relations) > 1]
    return [make_graph(rng, rng.choice(one if rng.random() < one_hop_frac else multi)) for _ in range(n)]


def write(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--train", type=int, default=1024)
    p.add_argument("--test", type=int, default=128)
    p.add_argument("--one_hop_frac", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, templates, seed in (("train", a.train, TRAIN_TEMPLATES, a.seed),
                                     ("test", a.test, TEST_TEMPLATES, a.seed + 1)):
        rows = make_split(random.Random(seed), templates, n, a.one_hop_frac)
        write(out / f"{name}.jsonl", rows)
        one = sum(r["hops"] == 1 for r in rows)
        print(f"wrote {n} rows to {out / f'{name}.jsonl'} ({one} 1-hop, {n - one} multi-hop)")


if __name__ == "__main__":
    main()
