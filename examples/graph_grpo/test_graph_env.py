"""CPU tests for the grader, the generator and the Halo environment (no model, no GPU).

The Halo episode tests are skipped where Halo is not importable; the rest need only the standard library.
"""

import datetime
import json
import random
import unittest

from graph_task import grade, holds, parse_graph, valid_endpoints
from make_dataset import (
    TEST_NOISE, TEST_SCHEMA, TRAIN_NOISE, TRAIN_SCHEMA, Config, chains, date_blind, make_split, oracle, simulate,
)

try:
    from graph_env import BUDGET_EXHAUSTED, GraphSearchEnvironment, episode_task
except ImportError:
    GraphSearchEnvironment = None

CFG = Config()
ROWS = {
    "train": make_split(random.Random(0), TRAIN_SCHEMA, 600, (2, 3, 4), CFG, "train"),
    "test": make_split(random.Random(1), TEST_SCHEMA, 300, (2, 3, 4), CFG, "test"),
    "test_long": make_split(random.Random(2), TEST_SCHEMA, 100, (5,), CFG, "test_long"),
}
ALL = [r for rows in ROWS.values() for r in rows]


def oracle_path(row):
    """(edges, answer, nodes to call neighbors on) along the path that holds on the row's date."""
    edges, node, path, visit = parse_graph(row["graph"]), row["start"], [], []
    for relation in json.loads(row["relations"]):
        visit.append(node)
        pick = oracle([(k, e) for k, e in edges.items() if e[0] == node], relation, row["date"])
        if pick is None:
            return None, None, visit
        path.append(pick)
        node = edges[pick][2]
    return path, node, visit


def grade_row(row, reply, seen=None, calls=None):
    edges = parse_graph(row["graph"])
    seen = list(edges) if seen is None else seen
    calls = row["hops"] if calls is None else calls
    return grade(json.dumps(reply), seen, calls, edges, row["start"], json.loads(row["relations"]),
                 row["date"], row["budget"])


class GraderTest(unittest.TestCase):
    def setUp(self):
        self.row = next(r for r in ROWS["train"] if r["answerable"] and r["hops"] == 3)
        self.none = next(r for r in ROWS["train"] if not r["answerable"])

    def test_half_open_dates(self):
        edge = ("a", "r", "b", "2024-01-01", "2024-02-01")
        self.assertTrue(holds(edge, "2024-01-01"))
        self.assertTrue(holds(edge, "2024-01-31"))
        self.assertFalse(holds(edge, "2024-02-01"))
        self.assertFalse(holds(edge, "2023-12-31"))
        self.assertTrue(holds(("a", "r", "b", "2024-01-01", None), "2030-01-01"))
        self.assertTrue(holds(("a", "r", "b"), "1999-01-01"))  # first-version edges have no dates

    def test_supported_path_scores(self):
        path, end, _ = oracle_path(self.row)
        self.assertEqual(grade_row(self.row, {"answer": end, "edges": path})["reward"], 1.0)

    def test_unobserved_citation_scores_zero(self):
        path, end, _ = oracle_path(self.row)
        self.assertEqual(grade_row(self.row, {"answer": end, "edges": path}, seen=path[:-1])["reward"], 0.0)

    def test_over_budget_scores_zero(self):
        path, end, _ = oracle_path(self.row)
        g = grade_row(self.row, {"answer": end, "edges": path}, calls=self.row["budget"] + 1)
        self.assertEqual(g["reward"], 0.0)
        self.assertTrue(g["over_budget"])
        self.assertEqual(grade_row(self.row, {"answer": end, "edges": path}, calls=self.row["budget"])["reward"], 1.0)

    def test_wrong_answer_and_abstaining_on_answerable_score_zero(self):
        path, _, _ = oracle_path(self.row)
        self.assertEqual(grade_row(self.row, {"answer": "nope", "edges": path})["reward"], 0.0)
        self.assertEqual(grade_row(self.row, {"answer": None, "edges": []})["reward"], 0.0)

    def test_edge_out_of_date_scores_zero(self):
        # Follow a same-relation edge that does not hold on the date, then its decoy branch to the end.
        edges, relations, date = parse_graph(self.row["graph"]), json.loads(self.row["relations"]), self.row["date"]
        first = next(k for k, e in edges.items()
                     if e[0] == self.row["start"] and e[1] == relations[0] and not holds(e, date))
        node, path = edges[first][2], [first]
        for relation in relations[1:]:
            path.append(next(k for k, e in edges.items() if e[0] == node and e[1] == relation and holds(e, date)))
            node = edges[path[-1]][2]
        self.assertEqual(grade_row(self.row, {"answer": node, "edges": path})["reward"], 0.0)

    def test_no_answer_question(self):
        for answer in (None, "none", "None", "null", ""):
            self.assertEqual(grade_row(self.none, {"answer": answer, "edges": []})["reward"], 1.0, answer)
        self.assertEqual(grade_row(self.none, {"edges": []})["reward"], 0.0)  # no answer key is not abstaining
        g = grade_row(self.none, {"answer": "someone", "edges": []})
        self.assertEqual(g["reward"], 0.0)
        self.assertFalse(g["answerable"])
        self.assertEqual(grade_row(self.none, {"answer": None, "edges": []}, calls=99)["reward"], 0.0)

    def test_unparseable_scores_zero(self):
        edges = parse_graph(self.row["graph"])
        g = grade("I think it is the second one.", list(edges), 1, edges, self.row["start"],
                  json.loads(self.row["relations"]), self.row["date"], self.row["budget"])
        self.assertEqual(g["reward"], 0.0)
        self.assertFalse(g["parsed"])


class GeneratorTest(unittest.TestCase):
    def test_labels_match_the_graph(self):
        for r in ALL:
            endpoints = valid_endpoints(parse_graph(r["graph"]), r["start"], json.loads(r["relations"]), r["date"])
            self.assertEqual(sorted(endpoints), json.loads(r["valid_endpoints"]))
            self.assertEqual(len(endpoints), int(r["answerable"]))
            self.assertEqual(r["answer"], next(iter(endpoints)) if endpoints else "none")

    def test_hops_budget_and_no_answer_share(self):
        for name, rows in ROWS.items():
            hops = {r["hops"] for r in rows}
            self.assertEqual(hops, {5} if name == "test_long" else {2, 3, 4})
            self.assertTrue(all(r["budget"] == r["hops"] + 1 for r in rows))
            self.assertEqual(sum(not r["answerable"] for r in rows), round(len(rows) * CFG.unanswerable))

    def test_schemas_disjoint(self):
        names = lambda s: {r.name for r in s} | {x for r in s for x in r.lookalikes}  # noqa: E731
        kinds = lambda s: {k for r in s for k in (*r.sources, r.target)}  # noqa: E731
        self.assertFalse(names(TRAIN_SCHEMA) & names(TEST_SCHEMA))
        self.assertFalse((names(TRAIN_SCHEMA) | set(TRAIN_NOISE)) & (names(TEST_SCHEMA) | set(TEST_NOISE)))
        relations = lambda rows: {e[1] for r in rows for e in parse_graph(r["graph"]).values()}  # noqa: E731
        self.assertFalse(relations(ROWS["train"]) & (relations(ROWS["test"]) | relations(ROWS["test_long"])))
        self.assertFalse(kinds(TRAIN_SCHEMA) & kinds(TEST_SCHEMA))
        self.assertGreaterEqual(len(chains(TEST_SCHEMA, 5)), 4)

    def test_graph_not_in_prompt(self):
        for r in ALL:
            edges = parse_graph(r["graph"])
            self.assertFalse(any(k in r["prompt"] for k in edges))
            others = {n for e in edges.values() for n in (e[0], e[2])} - {r["start"]}
            self.assertFalse(any(n in r["prompt"] for n in others))

    def test_every_path_node_has_date_decoys_that_chain(self):
        # Each step offers an out-of-date edge with the right relation whose branch completes the chain.
        for r in ROWS["train"] + ROWS["test_long"]:
            if not r["answerable"]:
                continue
            edges, relations, date = parse_graph(r["graph"]), json.loads(r["relations"]), r["date"]
            _, _, visit = oracle_path(r)
            for h, (node, relation) in enumerate(zip(visit, relations, strict=True)):
                decoys = [e for e in edges.values() if e[0] == node and e[1] == relation and not holds(e, date)]
                self.assertTrue(decoys, (r["id"], h))
                ends = set().union(*(valid_endpoints(edges, d[2], relations[h + 1:], date) for d in decoys))
                self.assertTrue(ends, (r["id"], h))

    def test_no_answer_nodes_are_never_empty(self):
        for r in ALL:
            if r["answerable"]:
                continue
            _, _, visit = oracle_path(r)
            self.assertTrue(any(e[0] == visit[-1] for e in parse_graph(r["graph"]).values()), r["id"])

    def test_shortcuts_fail_and_oracle_succeeds(self):
        for name, rows in ROWS.items():
            mean = lambda p: sum(simulate(r, p) for r in rows) / len(rows)  # noqa: E731
            self.assertEqual(mean(oracle), 1.0, name)
            self.assertLess(mean(date_blind), 0.2, name)
            self.assertAlmostEqual(mean(None), CFG.unanswerable, delta=0.01)

    def test_reproducible_and_randomized_ids(self):
        again = make_split(random.Random(0), TRAIN_SCHEMA, 600, (2, 3, 4), CFG, "train")
        self.assertEqual(again, ROWS["train"])
        self.assertGreater(len({r["start"] for r in ROWS["train"]}), 590)


class EvalToolsTest(unittest.TestCase):
    """check_overlap.py and metrics.py, on generated rows and hand-built episodes (no Halo, no server)."""

    def test_overlap_catches_a_relabelled_copy(self):
        from check_overlap import check
        row, rng = ROWS["train"][0], random.Random(5)
        graph = parse_graph(row["graph"])
        rename = {n: f"{n.rsplit('-', 1)[0]}-{rng.randrange(16 ** 6):06x}" for e in graph.values() for n in (e[0], e[2])}
        copy = {**row, "start": rename[row["start"]], "prompt": row["prompt"].replace(row["start"], rename[row["start"]]),
                "graph": json.dumps({f"x{i}": [rename[e[0]], e[1], rename[e[2]], *e[3:]]
                                     for i, e in enumerate(graph.values())})}
        report = check(ROWS["train"], "copy", [copy], False)
        self.assertEqual((report["prompt_in_train"], report["graph_in_train"]), (0, 0))
        self.assertEqual(report["structure_in_train"], 1)
        self.assertFalse(report["ok"])

    def test_held_out_splits_pass_the_overlap_check(self):
        from check_overlap import check
        for name in ("test", "test_long"):
            report = check(ROWS["train"], name, ROWS[name], True)
            self.assertTrue(report["ok"], report)

    def test_metrics_regrade_and_date_trap(self):
        from metrics import graph_block
        row = next(r for r in ROWS["test"] if r["answerable"])
        path, end, _ = oracle_path(row)
        edges, relations, date = parse_graph(row["graph"]), json.loads(row["relations"]), row["date"]
        node, blind = row["start"], []
        for relation in relations:  # the first edge with the right relation, whatever its dates
            blind.append(next(k for k, e in edges.items() if e[0] == node and e[1] == relation))
            node = edges[blind[-1]][2]
        def episode(reply, reward, sample):
            return {"id": row["id"], "sample_index": sample, "reward": reward, "stats": {"completion_tokens": 10},
                    "info": {"seen_edges": list(edges), "neighbors_calls": row["hops"], "final_response": json.dumps(reply)}}
        wrong = 0.0 if blind != path else 1.0
        meta = {"model": "m", "dataset": "d"}
        block = graph_block(meta, [episode({"answer": end, "edges": path}, 1.0, 0),
                                   episode({"answer": node, "edges": blind}, wrong, 1)], {row["id"]: row}, "f")
        self.assertEqual(block["supported"], (1.0 + wrong) / 2)
        self.assertEqual(block["calls_per_correct"], row["hops"])
        if blind != path and node not in valid_endpoints(edges, row["start"], relations, date):
            self.assertEqual(block["date_trap"], 0.5)
            self.assertEqual(block["mixed_groups"], 1.0)
        with self.assertRaises(AssertionError):  # a stored reward the grader disagrees with is an error
            graph_block(meta, [episode({"answer": end, "edges": path}, 0.0, 0)], {row["id"]: row}, "f")


@unittest.skipIf(GraphSearchEnvironment is None, "Halo is not importable")
class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.env = GraphSearchEnvironment()

    def tearDown(self):
        self.env.close()

    def episode(self, row, visit, reply):
        ids, _ = self.env.reset([row["prompt"]], [row])
        for i, node in enumerate(visit):
            tc = {"id": f"c{i}", "type": "function",
                  "function": {"name": "neighbors", "arguments": json.dumps({"node": node})}}
            self.env.step(ids, [""], [{"tool_calls": [tc]}])
        step = self.env.step(ids, [json.dumps(reply)])[0]
        metrics = self.env.rollout_metrics(step.trajectory)
        self.env.cleanup(ids)
        return step.trajectory, metrics

    def test_supported_episode(self):
        row = next(r for r in ROWS["test_long"] if r["answerable"])
        path, end, visit = oracle_path(row)
        trajectory, metrics = self.episode(row, visit, {"answer": end, "edges": path})
        self.assertEqual(trajectory.total_reward, 1.0)
        self.assertEqual(metrics["episode/neighbors_calls"], 5.0)
        tool_text = [m.content for m in trajectory.messages if m.role == "tool"][0]
        self.assertIn("valid_from", tool_text)

    def test_over_budget_episode(self):
        row = next(r for r in ROWS["train"] if r["answerable"] and r["hops"] == 2)
        path, end, visit = oracle_path(row)
        visit = visit + [visit[0]] * (row["budget"] + 1 - len(visit))
        trajectory, metrics = self.episode(row, visit, {"answer": end, "edges": path})
        self.assertEqual(trajectory.total_reward, 0.0)
        self.assertEqual(metrics["outcome/over_budget"], 1.0)
        self.assertEqual([m.content for m in trajectory.messages if m.role == "tool"][-1], BUDGET_EXHAUSTED)

    def test_abstaining_episode(self):
        row = next(r for r in ROWS["test"] if not r["answerable"])
        _, _, visit = oracle_path(row)
        trajectory, metrics = self.episode(row, visit, {"answer": None, "edges": []})
        self.assertEqual(trajectory.total_reward, 1.0)
        self.assertEqual(metrics["outcome/abstained"], 1.0)
        self.assertEqual(metrics["outcome/answerable"], 0.0)

    def test_dated_rows_need_date_and_budget(self):
        row = ROWS["train"][0]
        self.assertEqual(episode_task(row)[3:], (row["date"], row["budget"]))
        with self.assertRaises(ValueError):
            episode_task({k: v for k, v in row.items() if k != "date"})

    def test_parsed_dates_become_iso_strings(self):
        # Hugging Face datasets loads the date column as a datetime; grading must still compare dates as strings.
        row = next(r for r in ROWS["test"] if r["answerable"])
        parsed = datetime.datetime.fromisoformat(row["date"])
        self.assertEqual(episode_task({**row, "date": parsed})[3], row["date"])
        self.assertEqual(episode_task({**row, "date": parsed.date()})[3], row["date"])
        path, end, visit = oracle_path(row)
        trajectory, _ = self.episode({**row, "date": parsed}, visit, {"answer": end, "edges": path})
        self.assertEqual(trajectory.total_reward, 1.0)

if __name__ == "__main__":
    unittest.main()
