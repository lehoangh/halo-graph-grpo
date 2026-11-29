"""Halo's eval_env.py with graph_search registered. Same flags as Halo's script, e.g.:

python eval.py --env_type graph_search --dataset ./data/test.jsonl --context_fields graph start relations \
    valid_endpoints --base_url http://localhost:8000/v1 --model Qwen/Qwen3-1.7B --num_samples 4
"""

import os
import runpy
import sys

from halo.environments.registry import register_environment

from graph_env import GraphSearchEnvironment

register_environment("graph_search", lambda c: GraphSearchEnvironment(**c))

if __name__ == "__main__":
    script = os.path.join(os.environ["HALO_SRC"], "scripts/environments/inference/eval_env.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
