"""Per-episode graph-search environment for Halo environmental GRPO.

Each dataset row carries its own graph in episode context, never in the prompt. The model reads it only
through the `neighbors` tool. It earns 1.0 only when it answers with a path of edges it observed in this
episode, starting at the question's start node, following the required relations in order, and ending at
its answer.
"""

import json

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

SYSTEM_PROMPT = (
    "You answer questions about a graph you cannot see. Call the neighbors tool with a node ID to read that "
    "node's outgoing edges. A question may need several hops: follow one edge, then call neighbors on the node "
    "it reaches, until the path has as many edges as the question asks for. Only the current relation counts; "
    "ignore former, original, deprecated and unrelated edges. Then reply with only JSON: "
    '{"answer": "<last node of the path>", "edges": ["<edge ID>", ...]}, listing exactly the path edges in order.'
)


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def episode_graph(context):
    """(edges, start, relations) from episode context; edges map ID -> (source, relation, target)."""
    context = context or {}
    edges = {k: tuple(v) for k, v in _json(context["graph"]).items()}
    return edges, context["start"], list(_json(context["relations"]))


def parse_claim(response):
    """The outermost JSON object in the reply, tolerating surrounding prose or a code fence."""
    if not isinstance(response, str):
        return None
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        claim = json.loads(response[start : end + 1])
    except ValueError:
        return None
    return claim if isinstance(claim, dict) else None


def supported(response, seen, edges, start, relations):
    """Cited path observed, continuous from start, matching relations in order, ending at the answer."""
    claim = parse_claim(response)
    if claim is None:
        return False
    path = claim.get("edges")
    if not isinstance(path, list) or len(path) != len(relations):
        return False
    node = start
    for edge_id, relation in zip(path, relations, strict=True):
        if not isinstance(edge_id, str) or edge_id not in seen or edge_id not in edges:
            return False
        source, label, target = edges[edge_id]
        if source != node or label != relation:
            return False
        node = target
    return claim.get("answer") == node


def valid_endpoints(edges, start, relations):
    """Every node reachable from start by following relations in order (alternate paths included)."""
    frontier = {start}
    for relation in relations:
        frontier = {t for s, r, t in edges.values() if s in frontier and r == relation}
    return frontier


class GraphSearchEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 6
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # tool use itself earns nothing
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(self, system_prompt=SYSTEM_PROMPT, **kwargs):
        registry = NativeToolRegistry().register(NativeTool(
            name="neighbors", description="Read the outgoing edges of a graph node.",
            parameters=[ToolParameter("node", "string", "A node ID")], handler=self.neighbors,
        ))
        super().__init__(tool_registry=registry, system_prompt=system_prompt, **kwargs)

    def neighbors(self, node):
        # Evidence belongs to the episode: concurrent rollouts never share it.
        trajectory = self.active_trajectory()
        edges, _, _ = episode_graph(trajectory.info.get(CONTEXT_KEY))
        seen = trajectory.info.setdefault("seen_edges", [])
        results = []
        for edge_id, (source, relation, target) in edges.items():
            if source == node:
                results.append({"id": edge_id, "relation": relation, "target": target})
                if edge_id not in seen:
                    seen.append(edge_id)
        return json.dumps(results) if results else f"No outgoing edges for {node!r}."

    def _grade_episode(self, trajectory, context=None):
        edges, start, relations = episode_graph(trajectory.info.get(CONTEXT_KEY))
        seen = trajectory.info.get("seen_edges", ())
        return EpisodeGrade(float(supported(self._final_answer(trajectory), seen, edges, start, relations)))

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        edges, start, relations = episode_graph(trajectory.info.get(CONTEXT_KEY))
        claim = parse_claim(self._final_answer(trajectory))
        hit = claim is not None and claim.get("answer") in valid_endpoints(edges, start, relations)
        metrics["outcome/answer_only"] = float(hit)
        metrics["episode/edges_seen"] = float(len(trajectory.info.get("seen_edges", ())))
        return metrics
