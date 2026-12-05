"""Write the general-skills check: a stratified MMLU-Pro slice in the row format of Halo's exam_qa environment.

    python prepare_general.py data/general/mmlu_pro.jsonl                      # fetches the pinned file
    python prepare_general.py data/general/mmlu_pro.jsonl --source test.parquet  # or a local copy

MMLU-Pro (TIGER-Lab, MIT licence) has 14 subject categories and up to 10 options per question. The slice takes
--per_category questions from each category of the test split, chosen with --seed, so the same command always gives
the same rows. Run it on the base model and the trained one with the same settings: a drop shows what training cost.

    python eval.py --env_type exam_qa --dataset data/general/mmlu_pro.jsonl --context_fields choices \
        --group_by category --base_url <endpoint>/v1 --model <model> --num_examples 0 --num_samples 1
"""

import argparse
import hashlib
import json
import os
import random
import tempfile
import urllib.request
from collections import defaultdict

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
URL = f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{REVISION}/data/test-00000-of-00001.parquet"
SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
LETTERS = "ABCDEFGHIJ"


def fetch(url, sha256):
    path = os.path.join(tempfile.gettempdir(), f"mmlu-pro-test-{sha256[:12]}.parquet")
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        actual = hashlib.sha256(f.read()).hexdigest()
    if actual != sha256:
        os.remove(path)
        raise ValueError(f"{url}: SHA-256 {actual} is not the pinned {sha256}")
    return path


def read_rows(path):
    if path.endswith(".jsonl"):
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def convert(row):
    options = list(row["options"])  # as published: dropping any option would shift the answer letters
    if not 0 <= row["answer_index"] < min(len(options), len(LETTERS)) or LETTERS[row["answer_index"]] != row["answer"]:
        raise ValueError(f"question {row['question_id']}: answer {row['answer']!r} does not match its index")
    return {"id": f"mmlu-pro-{row['question_id']}", "prompt": row["question"].strip(), "choices": options,
            "answer": row["answer"], "category": row["category"]}


def stratified(rows, per_category, seed):
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    rng = random.Random(seed)
    picked = []
    for category in sorted(by_category):
        group = sorted(by_category[category], key=lambda r: r["question_id"])
        picked += rng.sample(group, min(per_category, len(group)))
    return sorted(picked, key=lambda r: (r["category"], r["question_id"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--source", help="local MMLU-Pro test .parquet or .jsonl; default: fetch the pinned revision")
    p.add_argument("--per_category", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rows = read_rows(a.source or fetch(URL, SHA256))
    out = [convert(r) for r in stratified(rows, a.per_category, a.seed)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    categories = sorted({r["category"] for r in out})
    print(f"{a.out}: {len(out)} questions, {len(categories)} categories, {a.per_category} per category, seed {a.seed}")


if __name__ == "__main__":
    main()
