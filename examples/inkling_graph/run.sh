#!/usr/bin/env bash
# CPU-only smoke test for White Circle Halo; no model, API keys, Docker or GPU.
# From the workspace root: bash examples/inkling_graph/run.sh [--test]
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
case "${1:-demo}" in
  demo) script=graph_smoke.py ;;
  --test) script=test_graph_smoke.py ;;
  *) printf 'Usage: bash run.sh [--test]\n' >&2; exit 2 ;;
esac
rev=9f32a5f707f0580d5fa0ced4182c52706e817c9f
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/halo-graph-smoke
src=$cache/halo-$rev
if [[ ! -f "$src/halo/environments/environment_base.py" ]]; then
  mkdir -p "$cache"
  tmp=$(mktemp -d "$cache/download.XXXXXXXX")
  trap 'rm -f "$tmp/src.tgz"; rmdir "$tmp" 2>/dev/null || true' EXIT
  curl -fsSL --retry 2 "https://codeload.github.com/whitecircle/halo/tar.gz/$rev" -o "$tmp/src.tgz"
  (cd "$tmp" && printf '%s  src.tgz\n' 'b9967de116676bd0ba01d91ee4a89696eae333fe861257ab743d909fa01d95eb' | shasum -a 256 -c -)
  tar -xzf "$tmp/src.tgz" -C "$tmp"
  mv "$tmp/halo-$rev" "$src"
fi
# Import the official source, not the unrelated terminal spinner named halo on PyPI.
# Only install what the CPU environment path needs, not the CUDA training stack.
venv=$cache/venv-$rev
if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.12 "$venv"; fi
uv pip install --python "$venv/bin/python" 'torch==2.11.0' 'transformers==5.23.0' \
  'openai==1.109.1' 'pydantic==2.12.3' 'httpx==0.28.1'
PYTHONPATH="$src" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "$venv/bin/python" "$example/$script"
