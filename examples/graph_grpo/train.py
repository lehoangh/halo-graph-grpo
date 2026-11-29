"""Halo environmental-GRPO entry point with the graph_search environment, without editing Halo's source.

Halo's Ray rollout actors resolve `environment_type` against a registry that only holds built-ins, so a
registration in this script alone would fail every rollout. Instead, `graph_search` is resolved to the class
itself, which Ray pickles to the actors (they import it from PYTHONPATH). The main process also registers the
name for the script's startup probe.
"""

import os
import runpy
import sys

import halo.trainers.grpo.environmental.trainer as env_trainer
from halo.environments.registry import register_environment

from graph_env import GraphSearchEnvironment

NAME = "graph_search"
register_environment(NAME, lambda c: GraphSearchEnvironment(**c))

_resolve = env_trainer._resolve_environment_spec


def _resolve_graph(environment_config, environment_cls, environment_kwargs):
    if environment_config is not None and environment_config.environment_type == NAME:
        return (GraphSearchEnvironment, environment_config.to_env_config()), {}
    return _resolve(environment_config, environment_cls, environment_kwargs)


env_trainer._resolve_environment_spec = _resolve_graph

if __name__ == "__main__":
    halo_src = os.environ["HALO_SRC"]
    script = os.path.join(halo_src, "scripts/training/grpo/environmental.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
