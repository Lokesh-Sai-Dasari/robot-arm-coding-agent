"""Score the coding agent on 9 tabletop tasks x N random layouts.

  python run_eval.py --oracle --seeds 10         # hand-written solutions: are the tasks solvable?
  python run_eval.py --smoke                     # 2 tasks x 1 layout with a local Ollama model
  python run_eval.py --seeds 10 --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from armagent.sim import TableTop, fetch_model
from armagent.tasks import make_tasks, layout

# method -> (rounds of code the model may write, refuse a DONE that follows an error)
METHODS = {"one_shot": (1, False), "agent": (4, False), "agent_must_fix": (4, True)}


def episode(job):
    task_name, seed, method, base_url, model = job
    blocks, zones = layout(seed, tower_start=task_name == "unstack")
    task = next(t for t in make_tasks(zones) if t.name == task_name)
    env = TableTop(blocks, zones)
    start = {b["name"]: (b["x"], b["y"], b["z"]) for b in env.describe()}
    if method == "oracle":
        from armagent.agent import Episode, run_code
        from armagent.oracle import SOLUTIONS
        ep = Episode(rounds=1)
        err = run_code(SOLUTIONS[task_name], env)
        env.settle(300)
        ep.errors = [err] if err else []
        ep.actions = env.actions
    else:
        from openai import OpenAI
        from armagent.agent import solve
        client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"), timeout=300)
        try:
            rounds, must_fix = METHODS[method]
            ep = solve(client, model, env, task.instruction, max_rounds=rounds, must_fix=must_fix)
        except Exception as e:  # a failed model call is a failed episode, not a crashed run
            from armagent.agent import Episode
            ep = Episode(errors=[f"model: {e}"])
    end = env.describe()
    ep.success = bool(task.check(start, end))
    return {"task": task_name, "seed": seed, "method": method, "success": ep.success, "rounds": ep.rounds,
            "actions": ep.actions, "errors": ep.errors, "done_after_error": ep.done_after_error,
            "seconds": round(ep.seconds, 2),
            "tokens": ep.prompt_tokens + ep.completion_tokens, "code": ep.code, "end": end}


def summarize(rows):
    per_task = defaultdict(list)
    for r in rows:
        per_task[r["task"]].append(r["success"])
    return {"episodes": len(rows),
            "success_rate": round(100 * sum(r["success"] for r in rows) / max(1, len(rows)), 1),
            "per_task": {k: f"{sum(v)}/{len(v)}" for k, v in per_task.items()},
            "episodes_with_error": sum(1 for r in rows if r["errors"]),
            "solved_despite_error": sum(1 for r in rows if r["errors"] and r["success"]),
            "said_done_after_error": sum(1 for r in rows if r.get("done_after_error")),
            "mean_rounds": round(statistics.mean(r["rounds"] for r in rows), 2),
            "median_seconds": round(statistics.median(r["seconds"] for r in rows), 1),
            "mean_tokens": round(statistics.mean(r["tokens"] for r in rows))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("MODEL", "qwen2.5:1.5b"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", default="one_shot,agent,agent_must_fix")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    fetch_model()
    names = [t.name for t in make_tasks({z: (0, 0) for z in ["red_zone", "green_zone", "blue_zone"]})]
    if a.tasks:
        names = a.tasks.split(",")
    methods = ["oracle"] if a.oracle else a.methods.split(",")
    if a.smoke:
        names, a.seeds, a.workers = ["red_on_blue", "swap"], 1, 2
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    metrics = {"model": None if a.oracle else a.model, "seeds": a.seeds, "tasks": names,
               "date": time.strftime("%Y-%m-%d"), "methods": {}}
    for m in methods:
        jobs = [(t, 1000 + s, m, a.base_url, a.model) for t in names for s in range(a.seeds)]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(episode, jobs))
        with open(out / f"episodes_{m}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        metrics["methods"][m] = summarize(rows) | {"wall_seconds": round(time.perf_counter() - t0, 1)}
        print(m, json.dumps(metrics["methods"][m]), flush=True)
    (out / ("metrics_oracle.json" if a.oracle else "metrics.json")).write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
