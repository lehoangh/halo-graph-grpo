"""Per-episode graph-search environment for Halo environmental GRPO.

Each dataset row carries its own graph in episode context, never in the prompt. The model reads it only
through the `neighbors` tool. The grader (graph_task.grade) gives 1.0 for a cited path of edges the model
observed in this episode, starting at the question's start node, following the required relations in order,
holding on the question's date and ending at its answer; or for abstaining when no such path exists. Going over
the question's call budget scores 0.

Dated rows need `date` and `budget` in context_fields; undated rows from the first generator still grade as before.
"""

import json

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from graph_task import as_json, grade, is_dated, iso_date, parse_claim, parse_graph, supported, valid_endpoints  # noqa: F401

SYSTEM_PROMPT = (
    "You answer questions about a graph you cannot see. Call the neighbors tool with a node ID to read that "
    "node's outgoing edges. Each edge has an id, a relation, a target, and the dates it holds: from valid_from up "
    "to but not including valid_to (null means it still holds). A question gives a start node, a date and a chain "
    "of relations. At each step take the edge whose relation is the next one in the chain and that holds on the "
    "date, then call neighbors on the node it reaches. Each call counts against the question's call budget, and "
    "going over the budget fails the question. If at some step no edge with the next relation holds on the date, "
    "the question has no answer. Reply with only JSON: "
    '{"answer": "<last node of the path>", "edges": ["<edge ID>", ...]}, listing exactly the path edges in order, '
    'or {"answer": null, "edges": []} when the question has no answer.'
)

BUDGET_EXHAUSTED = "Call budget exhausted: no more neighbors calls are allowed in this question."


def episode_task(context):
    """(edges, start, relations, date, budget) from episode context."""
    context = context or {}
    edges = parse_graph(context["graph"])
    date, budget = iso_date(context.get("date")), context.get("budget")
    if is_dated(edges) and (date is None or budget is None):
        raise ValueError("Dated graph rows need `date` and `budget` in context_fields, or grading ignores them.")
    return edges, context["start"], list(as_json(context["relations"])), date, None if budget is None else int(budget)


def episode_graph(context):
    """(edges, start, relations), kept for callers of the first version."""
    return episode_task(context)[:3]


class GraphSearchEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 8  # 5-hop held-out questions: 6 calls plus the answer
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # tool use itself earns nothing
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(self, system_prompt=SYSTEM_PROMPT, **kwargs):
        registry = NativeToolRegistry().register(NativeTool(
            name="neighbors", description="Read the outgoing edges of a graph node, with the dates each edge holds.",
            parameters=[ToolParameter("node", "string", "A node ID")], handler=self.neighbors,
        ))
        super().__init__(tool_registry=registry, system_prompt=system_prompt, **kwargs)

    def neighbors(self, node):
        # Evidence and call counts belong to the episode: concurrent rollouts never share them.
        trajectory = self.active_trajectory()
        edges, _, _, _, budget = episode_task(trajectory.info.get(CONTEXT_KEY))
        calls = trajectory.info["neighbors_calls"] = trajectory.info.get("neighbors_calls", 0) + 1
        if budget is not None and calls > budget:
            return BUDGET_EXHAUSTED
        seen = trajectory.info.setdefault("seen_edges", [])
        results = []
        for edge_id, edge in edges.items():
            if edge[0] != node:
                continue
            item = {"id": edge_id, "relation": edge[1], "target": edge[2]}
            if len(edge) == 5:
                item["valid_from"], item["valid_to"] = edge[3], edge[4]
            results.append(item)
            if edge_id not in seen:
                seen.append(edge_id)
        return json.dumps(results) if results else f"No outgoing edges for {node!r}."

    def _grade(self, trajectory):
        edges, start, relations, date, budget = episode_task(trajectory.info.get(CONTEXT_KEY))
        return grade(self._final_answer(trajectory), trajectory.info.get("seen_edges", ()),
                     trajectory.info.get("neighbors_calls", 0), edges, start, relations, date, budget)

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(self._grade(trajectory)["reward"])

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        g = self._grade(trajectory)
        metrics["outcome/answer_only"] = float(g["answer_only"])
        metrics["outcome/abstained"] = float(g["abstained"])
        metrics["outcome/over_budget"] = float(g["over_budget"])
        metrics["outcome/answerable"] = float(g["answerable"])
        metrics["episode/edges_seen"] = float(len(trajectory.info.get("seen_edges", ())))
        metrics["episode/neighbors_calls"] = float(trajectory.info.get("neighbors_calls", 0))
        return metrics
