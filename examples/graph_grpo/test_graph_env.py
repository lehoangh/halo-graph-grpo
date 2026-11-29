"""CPU tests for the per-episode graph environment and generator (no model, no GPU)."""

import json
import random
import unittest

from graph_env import GraphSearchEnvironment, episode_graph, valid_endpoints
from make_dataset import TEST_TEMPLATES, TRAIN_TEMPLATES, make_graph, make_split


def call(env, ids, node, call_id):
    tc = {"id": call_id, "type": "function", "function": {"name": "neighbors", "arguments": json.dumps({"node": node})}}
    return env.step(ids, [""], [{"tool_calls": [tc]}])[0]


def true_path(row):
    edges, start, relations = episode_graph(row)
    node, path, visited = start, [], [start]
    for r in relations:
        eid = next(k for k, (s, rel, _) in edges.items() if s == node and rel == r)
        path.append(eid)
        node = edges[eid][2]
        visited.append(node)
    return path, node, visited[:-1]


class GraphEnvTest(unittest.TestCase):
    def setUp(self):
        self.env = GraphSearchEnvironment()
        self.row = make_graph(random.Random(7), TRAIN_TEMPLATES[5])  # 2-hop

    def tearDown(self):
        self.env.close()

    def run_episode(self, visit, reply, row=None):
        row = row or self.row
        ids, _ = self.env.reset([row["prompt"]], [row])
        for i, n in enumerate(visit):
            call(self.env, ids, n, f"c{i}")
        step = self.env.step(ids, [json.dumps(reply)])[0]
        self.env.cleanup(ids)
        return step.trajectory.total_reward

    def test_observed_path_scores(self):
        path, end, visit = true_path(self.row)
        self.assertEqual(self.run_episode(visit, {"answer": end, "edges": path}), 1.0)

    def test_unobserved_citation_scores_zero(self):
        path, end, _ = true_path(self.row)
        self.assertEqual(self.run_episode([], {"answer": end, "edges": path}), 0.0)

    def test_wrong_answer_scores_zero(self):
        path, _, visit = true_path(self.row)
        self.assertEqual(self.run_episode(visit, {"answer": "nope", "edges": path}), 0.0)

    def test_graph_not_in_prompt(self):
        edges, _, _ = episode_graph(self.row)
        self.assertFalse(any(e in self.row["prompt"] for e in edges))

    def test_splits_disjoint_and_ids_randomized(self):
        train_rel = {t.relations for t in TRAIN_TEMPLATES}
        self.assertFalse(train_rel & {t.relations for t in TEST_TEMPLATES})
        rng = random.Random(1)
        rows = [make_graph(rng, TRAIN_TEMPLATES[0]) for _ in range(50)]
        self.assertGreater(len({r["answer"] for r in rows}), 45)
        for r in rows:
            edges, start, rel = episode_graph(r)
            self.assertEqual(valid_endpoints(edges, start, rel), {r["answer"]})

    def test_mix_and_decoys(self):
        rows = make_split(random.Random(3), TRAIN_TEMPLATES, 400, 0.75)
        one = sum(r["hops"] == 1 for r in rows) / len(rows)
        self.assertTrue(0.68 < one < 0.82)
        for r in rows:
            edges, start, rel = episode_graph(r)
            out = [e for e in edges.values() if e[0] == start]
            self.assertGreaterEqual(len(out), 2)  # true edge plus at least one decoy


if __name__ == "__main__":
    unittest.main()
