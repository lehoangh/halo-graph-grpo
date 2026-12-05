"""Task logic shared by the generator and the Halo environment, with no Halo import, so it runs anywhere.

An edge is (source, relation, target) or, in dated graphs, (source, relation, target, valid_from, valid_to) with
ISO dates. It holds on date D when valid_from <= D and (valid_to is None or D < valid_to). A question names a
start node, a chain of relations and a date. Its answer is the node reached by following, at each step, the edge
with the next relation that holds on the date. When no such path exists, the right reply is to abstain.
"""

import datetime
import json

ABSTAIN = {None, "", "none", "null", "no answer", "unanswerable"}


def as_json(value):
    return json.loads(value) if isinstance(value, str) else value


def iso_date(value):
    """A row's date as YYYY-MM-DD. Hugging Face datasets, which Halo loads rows with, parses an ISO date column into a
    datetime, and a datetime does not compare with the edges' string dates."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    raise ValueError(f"A date must be an ISO date string, got {value!r}")


def parse_graph(graph):
    return {k: tuple(v) for k, v in as_json(graph).items()}


def is_dated(edges):
    return any(len(e) == 5 for e in edges.values())


def holds(edge, date):
    if date is None or len(edge) == 3:
        return True
    _, _, _, valid_from, valid_to = edge
    return valid_from <= date and (valid_to is None or date < valid_to)


def valid_endpoints(edges, start, relations, date=None):
    """Every node reachable from start by following relations in order over edges that hold on date."""
    frontier = {start}
    for relation in relations:
        frontier = {e[2] for e in edges.values() if e[0] in frontier and e[1] == relation and holds(e, date)}
    return frontier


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


def is_abstention(claim):
    """An explicit null-like answer. A reply without an "answer" key is neither an abstention nor an answer."""
    if "answer" not in claim:
        return False
    answer = claim["answer"]
    return answer is None or (isinstance(answer, str) and answer.strip().lower() in ABSTAIN)


def path_supported(claim, seen, edges, start, relations, date=None):
    """Cited path observed, continuous from start, matching relations in order, holding on date, ending at the answer."""
    path = claim.get("edges")
    if not isinstance(path, list) or len(path) != len(relations):
        return False
    node = start
    for edge_id, relation in zip(path, relations, strict=True):
        if not isinstance(edge_id, str) or edge_id not in seen or edge_id not in edges:
            return False
        edge = edges[edge_id]
        if edge[0] != node or edge[1] != relation or not holds(edge, date):
            return False
        node = edge[2]
    return claim.get("answer") == node


def supported(response, seen, edges, start, relations, date=None):
    claim = parse_claim(response)
    return claim is not None and not is_abstention(claim) and path_supported(claim, seen, edges, start, relations, date)


def grade(response, seen, calls, edges, start, relations, date=None, budget=None):
    """Reward and diagnostics for one episode. Over the call budget scores 0. On a question with no answer,
    abstaining scores 1. Otherwise the reply must cite a supported path (see path_supported)."""
    endpoints = valid_endpoints(edges, start, relations, date)
    claim = parse_claim(response)
    abstained = claim is not None and is_abstention(claim)
    over_budget = budget is not None and calls > budget
    if claim is None or over_budget:
        reward = 0.0
    elif not endpoints:
        reward = float(abstained)
    else:
        reward = float(not abstained and path_supported(claim, seen, edges, start, relations, date))
    answer_only = claim is not None and (abstained if not endpoints else claim.get("answer") in endpoints)
    return {
        "reward": reward,
        "answerable": bool(endpoints),
        "abstained": abstained,
        "over_budget": over_budget,
        "answer_only": bool(answer_only),
        "parsed": claim is not None,
    }
