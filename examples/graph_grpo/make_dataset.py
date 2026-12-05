"""Write reproducible synthetic graph-search rows as JSONL: the hardened task (v2).

    python make_dataset.py OUT_DIR [--train 2048 --dev 128 --test 192 --test_long 128 --seed 0]

Each row is one question about its own small graph, which lives in the row and never in the prompt. The question
gives a start node, a date and a chain of relations. Hardening, following the topic brief:

1. Chains of 2 to 4 relations in train, dev and test. 5-relation chains appear only in test_long.
2. Every edge carries the dates it holds. At each node on the path, the next relation has a history of 2 to 4
   edges with non-overlapping dates, and only one holds on the question's date. Some boundaries fall within a
   week of the date.
3. Chaining decoys: each edge in that history that does not hold leads to a node of the right kind, from which
   the rest of the chain continues with edges that do hold. A reader who ignores dates reaches a wrong answer
   through a path that looks complete. Look-alike relations and noise edges add more distractors.
4. Call budget = hops + 1 neighbors calls, stated in the question. Going over it scores 0.
5. 15% of questions have no answer: at one step no edge with the next relation holds on the date. Abstaining
   scores 1 there.

The brief's sixth item, the shortest of several valid paths, does not apply: with a fixed relation chain every
valid path has the same length, and answers here are unique.

Train and dev use one relation schema. Test and test_long use a disjoint one (other relation names, node kinds
and wording), so held-out results measure transfer to unseen templates. Node and edge IDs are random per row.
Stats, including the scores of shortcut policies that a sound task must defeat, go to OUT_DIR/stats.json.
"""

import argparse
import datetime as dt
import json
import pathlib
import random
from dataclasses import asdict, dataclass

from graph_task import grade, holds, parse_graph, valid_endpoints


@dataclass(frozen=True)
class Relation:
    name: str
    sources: tuple[str, ...]  # node kinds it leaves from
    target: str  # node kind it reaches
    phrase: str  # noun phrase for the question, formatted with {x}
    lookalikes: tuple[str, ...]  # other relations from the same node to the same kind of node


R = Relation
TRAIN_SCHEMA = (
    R("assigned_to", ("ticket",), "engineer", "the engineer assigned to {x}", ("reviewed_by", "reported_by", "assigned_to_backup")),
    R("member_of", ("engineer",), "team", "the team of {x}", ("collaborates_with", "member_of_guild", "rotates_into")),
    R("led_by", ("team",), "person", "the lead of {x}", ("advised_by", "sponsored_by", "led_by_interim")),
    R("works_at", ("engineer", "person"), "office", "the office of {x}", ("visits", "works_at_remote", "registered_at")),
    R("located_in", ("office", "depot"), "city", "the city of {x}", ("ships_to", "located_near", "billed_in")),
    R("part_of", ("city",), "region", "the region of {x}", ("borders", "part_of_metro", "served_by")),
    R("contains", ("order",), "part", "the part in {x}", ("references", "contains_optional", "returned_part")),
    R("stocked_at", ("part",), "depot", "the depot stocking {x}", ("ordered_from", "stocked_at_overflow", "returned_to")),
    R("run_by", ("depot",), "person", "the manager of {x}", ("inspected_by", "run_by_deputy", "audited_by")),
    R("supplied_by", ("part",), "vendor", "the supplier of {x}", ("distributed_by", "supplier_candidate", "competitor_of")),
    R("based_in", ("vendor",), "city", "the home city of {x}", ("sells_in", "registered_in", "based_near")),
)
TEST_SCHEMA = (
    R("attended_by", ("patient",), "doctor", "the attending physician of {x}", ("referred_by", "consulted_by", "attended_by_resident")),
    R("affiliated_with", ("doctor",), "hospital", "the hospital of {x}", ("trained_at", "affiliated_with_partner", "lectures_at")),
    R("in_network", ("hospital",), "network", "the network of {x}", ("partners_with", "in_network_pending", "insured_by")),
    R("chaired_by", ("network",), "executive", "the chair of {x}", ("advised_by_board", "chaired_by_acting", "founded_by")),
    R("resides_in", ("executive", "developer"), "county", "the home county of {x}", ("commutes_to", "resides_in_seasonal", "votes_in")),
    R("in_state", ("county",), "state", "the state of {x}", ("borders_state", "in_state_district", "taxed_by")),
    R("in_county", ("airport",), "county", "the county of {x}", ("near_county", "in_county_annex", "serves_county")),
    R("flown_on", ("flight",), "aircraft", "the aircraft of {x}", ("flown_on_backup", "scheduled_on", "inspected_on")),
    R("registered_to", ("aircraft",), "airline", "the airline of {x}", ("leased_to", "registered_to_lessor", "maintained_by")),
    R("hub_at", ("airline",), "airport", "the hub of {x}", ("serves", "hub_at_seasonal", "codeshares_at")),
    R("default_branch", ("repo",), "branch", "the default branch of {x}", ("stale_branch", "default_branch_proposed", "release_branch")),
    R("head_commit", ("branch",), "commit", "the head commit of {x}", ("merge_base", "head_commit_draft", "reverted_commit")),
    R("authored_by", ("commit",), "developer", "the author of {x}", ("reviewed_by_dev", "co_authored_by", "committed_by")),
)
# Unrelated edges added to every graph. Each schema has its own names, so the held-out schema shares no relation.
TRAIN_NOISE = ("mentions", "related_to", "tagged", "linked_from")
TEST_NOISE = ("cites", "associated_with", "labelled", "referenced_by")
FIRST_DAY, LAST_DAY = dt.date(2019, 1, 1).toordinal(), dt.date(2025, 6, 30).toordinal()


@dataclass(frozen=True)
class Config:
    unanswerable: float = 0.15  # share of questions with no answer
    history: tuple[int, int] = (2, 4)  # edges with the next relation at each path node (one holds)
    lookalikes: tuple[int, int] = (0, 2)  # look-alike relation edges at each path node
    tight: float = 0.3  # chance a date boundary falls within a week of the question's date
    missing: float = 0.2  # share of no-answer breaks where the relation is absent rather than out of date
    slack: int = 1  # budget = hops + slack


def chains(schema, hops):
    """Every (start kind, relations) walk of exactly `hops` relations through the schema."""
    out = []

    def walk(kind, path):
        if len(path) == hops:
            out.append((path[0][1], tuple(r for r, _ in path)))
            return
        for r in schema:
            if kind in r.sources:
                walk(r.target, path + [(r, kind)])

    for kind in sorted({k for r in schema for k in r.sources}):
        walk(kind, [])
    return out


def iso(day):
    return None if day is None else dt.date.fromordinal(day).isoformat()


def history(rng, day, m, holding, tight):
    """m non-overlapping [from, to) day intervals (to None = open), sorted. Exactly one holds on day iff holding."""
    near = lambda: rng.randint(0, 6) if rng.random() < tight else rng.randint(7, 600)  # noqa: E731
    span = lambda: rng.randint(30, 700)  # noqa: E731
    gap = lambda: 0 if rng.random() < 0.7 else rng.randint(1, 200)  # noqa: E731
    if holding:
        before = rng.randint(0, m - 1)
        after = m - 1 - before
        lo = day - near()
        hi = day + 1 + near() if after or rng.random() < 0.5 else None
        middle = [(lo, hi)]
        end_before, start_after = lo - gap(), None if hi is None else hi + gap()
    else:  # every interval ends on or before day, or starts after it
        before = rng.randint(0, m)
        after = m - before
        middle = []
        end_before, start_after = day - near(), day + 1 + near()
    earlier, cursor = [], end_before
    for i in range(before):
        end = cursor if i == 0 else cursor - gap()
        start = end - span()
        earlier.insert(0, (start, end))
        cursor = start
    later, cursor = [], start_after
    for i in range(after):
        start = cursor if i == 0 else cursor + gap()
        end = start + span() if i < after - 1 or rng.random() < 0.5 else None
        later.append((start, end))
        cursor = end
    return earlier + middle + later


def make_row(rng, chain, answerable, cfg, row_id):
    start_kind, rels = chain
    hops = len(rels)
    used, edges = set(), {}
    day = rng.randint(FIRST_DAY, LAST_DAY)

    def node(kind):
        while (n := f"{kind}-{rng.randrange(16**4):04x}") in used:
            pass
        used.add(n)
        return n

    def edge(source, relation, target, interval):
        while (e := f"e{rng.randrange(10**4):04d}") in edges:
            pass
        edges[e] = [source, relation, target, iso(interval[0]), iso(interval[1])]

    def held():
        return history(rng, day, 1, True, cfg.tight)[0]

    def decoy_chain(current, rest):
        # A wrong branch that continues with the remaining relations, all holding on the date.
        for r in rest:
            target = node(r.target)
            edge(current, r.name, target, held())
            if rng.random() < 0.5:
                edge(current, r.name, node(r.target), history(rng, day, 1, False, cfg.tight)[0])
            if rng.random() < 0.3:
                edge(current, rng.choice(r.lookalikes), node(r.target), held())
            current = target

    break_at = None if answerable else rng.randrange(hops)
    path = [node(start_kind)]
    for h, r in enumerate(rels):
        holding = h != break_at
        m = rng.randint(*cfg.history)
        if not holding and rng.random() < cfg.missing:
            m = 0
        nxt = None
        for interval in history(rng, day, m, holding, cfg.tight) if m else []:
            target = node(r.target)
            edge(path[h], r.name, target, interval)
            if interval[0] <= day and (interval[1] is None or day < interval[1]):
                nxt = target
            else:
                decoy_chain(target, rels[h + 1:])
        low, high = cfg.lookalikes
        # A node whose relation is missing still has edges, so an empty reply never gives the answer away.
        for name in rng.sample(r.lookalikes, rng.randint(max(low, 1), max(high, 1)) if m == 0 else rng.randint(low, high)):
            edge(path[h], name, node(r.target), held())
        if not holding:
            break
        path.append(nxt)
    nodes = sorted(used)
    for _ in range(rng.randint(1, 3)):
        edge(rng.choice(nodes), rng.choice(TEST_NOISE if rels[0] in TEST_SCHEMA else TRAIN_NOISE), rng.choice(nodes), held())
    items = list(edges.items())
    rng.shuffle(items)
    edges = dict(items)

    start, date, relations = path[0], iso(day), [r.name for r in rels]
    endpoints = sorted(valid_endpoints(parse_graph(edges), start, relations, date))
    assert len(endpoints) == int(answerable), (row_id, endpoints)
    phrase = start
    for r in rels:
        phrase = r.phrase.format(x=phrase)
    budget = hops + cfg.slack
    prompt = (f"As of {date}, which node is {phrase}? Follow these relations from {start}, in order: "
              f"{', '.join(relations)}. You may call neighbors at most {budget} times. "
              f"If no such path holds on {date}, abstain.")
    return {
        "id": row_id,
        "prompt": prompt,
        "answer": endpoints[0] if endpoints else "none",
        "answerable": answerable,
        "valid_endpoints": json.dumps(endpoints),
        "graph": json.dumps(edges),
        "start": start,
        "relations": json.dumps(relations),
        "date": date,
        "budget": budget,
        "hops": hops,
        "chain": f"{start_kind}:{'>'.join(relations)}",
        "break_at": break_at,
    }


def make_split(rng, schema, n, hops_choices, cfg, name):
    """n rows, hop counts balanced and no-answer questions spread evenly across them."""
    n_none = round(n * cfg.unanswerable)
    plan = [(hops_choices[i % len(hops_choices)], i >= n_none) for i in range(n)]
    rng.shuffle(plan)
    by_hops = {h: chains(schema, h) for h in set(hops_choices)}
    return [make_row(rng, rng.choice(by_hops[h]), ok, cfg, f"{name}-{i:04d}") for i, (h, ok) in enumerate(plan)]


# Shortcut policies: walk the chain with one neighbors call per hop and pick an edge from what the call returns.
def oracle(out, relation, date):
    return next((k for k, e in out if e[1] == relation and holds(e, date)), None)


def date_blind(out, relation, date):
    return next((k for k, e in out if e[1] == relation), None)


def never_abstain(out, relation, date):
    return oracle(out, relation, date) or date_blind(out, relation, date) or (out[0][0] if out else None)


def simulate(row, policy):
    """Reward of a scripted episode under the real grader."""
    edges, relations = parse_graph(row["graph"]), json.loads(row["relations"])
    date, budget, node = row["date"], row["budget"], row["start"]
    seen, calls, path = [], 0, []
    reply = {"answer": None, "edges": []}
    if policy is not None:
        for relation in relations:
            calls += 1
            out = [(k, e) for k, e in edges.items() if e[0] == node]
            seen += [k for k, _ in out]
            pick = policy(out, relation, date)
            if pick is None:
                break
            path.append(pick)
            node = edges[pick][2]
        else:
            reply = {"answer": node, "edges": path}
    return grade(json.dumps(reply), seen, calls, edges, row["start"], relations, date, budget)["reward"]


POLICIES = {"oracle": oracle, "date_blind": date_blind, "never_abstain": never_abstain, "always_abstain": None}


def split_stats(rows):
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    hops = sorted({r["hops"] for r in rows})
    return {
        "rows": len(rows),
        "hops": {h: sum(r["hops"] == h for r in rows) for h in hops},
        "unanswerable": sum(not r["answerable"] for r in rows),
        "chains": len({r["chain"] for r in rows}),
        "mean_edges": mean([len(json.loads(r["graph"])) for r in rows]),
        "shortcut_reward": {name: mean([simulate(r, p) for r in rows]) for name, p in POLICIES.items()},
        "date_blind_by_hops": {h: mean([simulate(r, date_blind) for r in rows if r["hops"] == h]) for h in hops},
    }


def write(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def ints(text):
    return tuple(int(x) for x in text.split(","))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--train", type=int, default=2048)
    p.add_argument("--dev", type=int, default=128, help="train schema, fresh graphs")
    p.add_argument("--test", type=int, default=192, help="held-out schema, same hop counts as train")
    p.add_argument("--test_long", type=int, default=128, help="held-out schema, longer chains")
    p.add_argument("--hops", type=ints, default=(2, 3, 4))
    p.add_argument("--long_hops", type=ints, default=(5,))
    p.add_argument("--unanswerable", type=float, default=Config.unanswerable)
    p.add_argument("--history", type=ints, default=Config.history, help="min,max")
    p.add_argument("--lookalikes", type=ints, default=Config.lookalikes, help="min,max")
    p.add_argument("--tight", type=float, default=Config.tight)
    p.add_argument("--slack", type=int, default=Config.slack)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cfg = Config(a.unanswerable, a.history, a.lookalikes, a.tight, Config.missing, a.slack)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = (("train", TRAIN_SCHEMA, a.train, a.hops, a.seed), ("test", TEST_SCHEMA, a.test, a.hops, a.seed + 1),
              ("test_long", TEST_SCHEMA, a.test_long, a.long_hops, a.seed + 2),
              ("dev", TRAIN_SCHEMA, a.dev, a.hops, a.seed + 3))
    stats = {"config": {**asdict(cfg), "seed": a.seed, "hops": a.hops, "long_hops": a.long_hops}, "splits": {}}
    for name, schema, n, hops, seed in splits:
        if n <= 0:
            continue
        rows = make_split(random.Random(seed), schema, n, hops, cfg, name)
        write(out / f"{name}.jsonl", rows)
        s = stats["splits"][name] = split_stats(rows)
        print(f"{name}: {n} rows, hops {s['hops']}, {s['unanswerable']} no-answer, {s['chains']} chains, "
              f"{s['mean_edges']} edges/graph, shortcut rewards {s['shortcut_reward']}")
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    main()
