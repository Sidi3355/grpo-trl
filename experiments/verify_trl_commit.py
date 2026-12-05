"""Rerun a sample of the committed runs against whichever Think-Reason-Learn is importable.

    PYTHONPATH=/path/to/think-reason-learn python experiments/verify_trl_commit.py

Every run in this study is deterministic given its seed, so a library change
that leaves ``VerifiableRL`` alone must reproduce the committed records
exactly. This reruns every arm of the main comparison on every condition for
one seed (60 runs), rebuilding the frozen classifier from scratch with the
importable library instead of reading the cache, and compares every checkpoint
with the record under ``results/raw/e1``. It writes
``results/verify/trl_<commit>.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARMS = ("mc_default", "mc_tuned", "ppo", "grpo", "grpo_nostd")
METRICS = ("ret", "f05", "bal_acc", "n_slots", "precision", "recall")


def library_commit() -> str:
    """The commit of the importable library, if it is a git checkout."""
    import think_reason_learn

    folder = Path(think_reason_learn.__file__).resolve().parent
    try:
        return subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        from grpo_trl import TRL_COMMIT

        return TRL_COMMIT


def rerun(job: tuple[str, str, str, int, str]) -> dict[str, Any]:
    import torch

    from grpo_trl import run

    dataset, regime, arm_name, seed, cache = job
    torch.set_num_threads(1)
    run.CACHE = Path(cache)  # rebuild the classifier with this library, not the cached one
    committed = json.loads(
        (run.RESULTS / "raw" / "e1" / f"{dataset}__{regime}__{arm_name}__s{seed}.json").read_text()
    )
    start = time.time()
    problem = run.build_problem(dataset, seed, regime)
    record = run.run_arm(problem, committed["arm"], committed["settings"], committed["budget"])
    worst, where = 0.0, ""
    same_length = len(record["checkpoints"]) == len(committed["checkpoints"])
    for new, old in zip(record["checkpoints"], committed["checkpoints"], strict=False):
        for split in ("val", "test"):
            for metric in METRICS:
                gap = abs(new[split][metric] - old[split][metric])
                if gap > worst:
                    worst, where = gap, f"{split}.{metric}@{old['fraction']:g}"
        for counter in ("compute", "transitions", "episodes"):
            if new[counter] != old[counter]:
                worst, where = max(worst, 1.0), f"{counter}@{old['fraction']:g}"
    return {
        "run": f"{dataset}__{regime}__{arm_name}__s{seed}",
        "max_abs_diff": worst,
        "where": where,
        "same_checkpoints": same_length,
        "test_ret_new": record["final"]["test"]["ret"],
        "test_ret_committed": committed["final"]["test"]["ret"],
        "seconds": time.time() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    from grpo_trl import configs
    from grpo_trl.run import RESULTS

    commit = library_commit()
    with tempfile.TemporaryDirectory() as scratch:
        # only the classifier cache moves; the slot-feature pools do not depend on the library
        jobs = [
            (dataset, regime, arm, args.seed, scratch)
            for dataset in configs.DATASETS
            for regime in configs.REGIMES
            for arm in ARMS
        ]
        rows = []
        with mp.get_context("spawn").Pool(args.workers) as workers:
            for done, row in enumerate(workers.imap_unordered(rerun, jobs), 1):
                rows.append(row)
                print(
                    f"[{done}/{len(jobs)}] {row['run']:45s} max diff {row['max_abs_diff']:.3g} "
                    f"{row['where']}",
                    flush=True,
                )
    rows.sort(key=lambda r: r["run"])
    summary = {
        "library_commit": commit,
        "runs": len(rows),
        "identical": sum(r["max_abs_diff"] == 0.0 and r["same_checkpoints"] for r in rows),
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
        "rows": rows,
    }
    out = RESULTS / "verify" / f"trl_{commit[:7]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"{summary['identical']}/{summary['runs']} identical; wrote {out}")


if __name__ == "__main__":
    main()
