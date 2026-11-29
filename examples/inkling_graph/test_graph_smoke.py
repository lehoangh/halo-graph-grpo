import json
import unittest

from graph_smoke import EDGES, QUESTION, START, GraphEnvironment, look, supported


def answer(*edges, node="depot-7"):
    return json.dumps({"answer": node, "edges": edges})


class GraphSmokeTests(unittest.TestCase):
    def setUp(self):
        self.env = GraphEnvironment()
        self.addCleanup(self.env.close)

    def test_paths_and_isolation(self):
        for part, path in [("part-K", ("e1", "e2")), ("part-M", ("e5", "e6"))]:
            with self.subTest(part=part):
                ids, _ = self.env.reset([QUESTION, QUESTION])
                first = look(self.env, ids[:1], START, "root")
                self.assertEqual(first.observation[-1]["role"], "tool")
                self.assertEqual(first.observation[-1]["tool_call_id"], "root")
                self.assertIn(part, first.observation[-1]["content"])
                self.assertNotIn("depot-7", first.observation[-1]["content"])
                look(self.env, ids[:1], part, "part")
                steps = self.env.step(ids, [answer(*path)] * 2)
                self.assertTrue(all(step.done for step in steps))
                self.assertEqual([s.trajectory.total_reward for s in steps], [1.0, 0.0])
                self.env.cleanup(ids)

    def test_wrong_or_missing_proof(self):
        for reply in ["depot-7", 'null', '{"edges": [{}]}', answer("e2", "e1"),
                      answer("e1", "e6"), answer("e3", "e4", node="depot-2"),
                      answer("e1", "bogus"), answer("e1", "e2", node="depot-2")]:
            with self.subTest(reply=reply):
                self.assertFalse(supported(reply, EDGES))

    def test_tool_calls_alone_earn_nothing(self):
        ids, _ = self.env.reset([QUESTION])
        for i in range(self.env.max_turns):
            step = look(self.env, ids, START, f"retry-{i}")
        self.assertTrue(step.done and step.truncated)
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.env.cleanup(ids)


if __name__ == "__main__":
    unittest.main()
