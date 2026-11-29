"""Exercise Halo environmental-GRPO's episode API on a synthetic graph, without an LLM."""

import json

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

# One deliberately small fixture for testing wiring, not a training or evaluation set.
START = "order-A"
QUESTION = "Which warehouse currently stocks a replacement part for order-A? Cite the two edges."
# ID: (source, relation, target). Either replacement is a valid route to the answer.
EDGES = {
    "e1": (START, "replacement", "part-K"),
    "e2": ("part-K", "stocked_at", "depot-7"),
    "e3": (START, "original", "part-J"),
    "e4": ("part-J", "stocked_at", "depot-2"),
    "e5": (START, "replacement", "part-M"),
    "e6": ("part-M", "stocked_at", "depot-7"),
}


def supported(response, seen):
    """Check observed edge IDs, continuity, relation semantics, and answer endpoint."""
    try:
        claim = json.loads(response)
    except (ValueError, TypeError):
        return False
    if not isinstance(claim, dict):
        return False
    path = claim.get("edges")
    if not isinstance(path, list) or len(path) != 2:
        return False
    node = START
    for edge_id, relation in zip(path, ("replacement", "stocked_at"), strict=True):
        if not isinstance(edge_id, str) or edge_id not in seen or edge_id not in EDGES:
            return False
        source, label, target = EDGES[edge_id]
        if source != node or label != relation:
            return False
        node = target
    return claim.get("answer") == node


class GraphEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 4
    # Do not pay for tool use itself: only supported answers should earn reward.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, **kwargs):
        registry = NativeToolRegistry().register(NativeTool(
            name="neighbors", description="Read outgoing graph edges for a node.",
            parameters=[ToolParameter("node", "string", "A node ID")], handler=self.neighbors,
        ))
        super().__init__(tool_registry=registry, system_prompt=(
            'Use neighbors to find evidence. Reply with JSON: '
            '{"answer":"node ID","edges":["first edge ID","second edge ID"]}.'
        ), **kwargs)

    def neighbors(self, node):
        # One environment can host concurrent rollouts. Never share evidence between them.
        seen = self.active_trajectory().info.setdefault("seen_edges", [])
        results = []
        for edge_id, (source, relation, target) in EDGES.items():
            if source == node:
                results.append({"id": edge_id, "relation": relation, "target": target})
                if edge_id not in seen:
                    seen.append(edge_id)
        return json.dumps(results)

    def _grade_episode(self, trajectory, context=None):
        valid = supported(self._final_answer(trajectory), trajectory.info.get("seen_edges", ()))
        return EpisodeGrade(float(valid))


def look(env, ids, node, call_id):
    """Feed in the structured call a rollout server would have parsed from model output."""
    call = {"id": call_id, "type": "function", "function": {
        "name": "neighbors", "arguments": json.dumps({"node": node}),
    }}
    return env.step(ids, [""], [{"tool_calls": [call]}])[0]


def demo():
    env = GraphEnvironment()
    try:
        print("Scripted Halo episodes (CPU; no model inference or training)")
        print(QUESTION)
        for label, nodes, answer, path in (
            ("supported", [START, "part-K"], "depot-7", ["e1", "e2"]),
            ("right answer, unseen citations", [], "depot-7", ["e1", "e2"]),
            ("original part, not replacement", [START, "part-J"], "depot-2", ["e3", "e4"]),
        ):
            ids, _ = env.reset([QUESTION])
            for i, node in enumerate(nodes):
                result = look(env, ids, node, f"call-{i}")
                print(f"  neighbors({node}) -> {result.observation[-1]['content']}")
            reply = json.dumps({"answer": answer, "edges": path})
            result = env.step(ids, [reply])[0]
            print(f"{label}: {reply} -> reward {result.trajectory.total_reward:.1f}")
            env.cleanup(ids)
    finally:
        env.close()


if __name__ == "__main__":
    demo()
