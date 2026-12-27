#!/usr/bin/env python3
"""Check a finished `eval.py` run before it is called a result.

  python check_run.py <run folder> [--manifest SHA256SUMS]

Recomputes every average from the episode files, and exits 1 if an episode is
missing, crashed, resumed or was played without a single model call. BALROG
leaves crashed episodes out of its average without saying so, which is why this
exists. Bugs of our own agent are counted too: each cost the episode a move or
a plan, so they lower the score and do not void it.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

PER_TASK = {"nle": 5, "minihack": 5, "babyai": 10, "crafter": 10, "babaisai": 3, "textworld": 10}
TASKS = {"nle": 1, "minihack": 8, "babyai": 5, "crafter": 1, "babaisai": 40, "textworld": 3}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--manifest", help="write the sha256 of every file of the run here")
    a = p.parse_args()
    bad = []
    episodes = defaultdict(lambda: defaultdict(list))
    seeds, models, agents = Counter(), Counter(), Counter()
    tokens = [0, 0]
    for env in PER_TASK:
        for root, _, files in os.walk(os.path.join(a.run, env)):
            for f in files:
                if f.endswith(".json") and not f.endswith("_summary.json"):
                    path = os.path.join(root, f)
                    e = json.load(open(path))
                    episodes[env][e["task"]].append(e["progression"])
                    seeds[(env, e["task"], e.get("seed"))] += 1
                    models[e["client"]["model_id"]] += 1
                    agents[e["agent"]["type"]] += 1
                    if not e["output_tokens"]:
                        bad.append(f"no model call in {path}")
                    tokens[0] += e["input_tokens"]
                    tokens[1] += e["output_tokens"]
                    if not os.path.getsize(path[:-5] + ".csv"):
                        bad.append(f"empty trajectory: {path}")
    means, errors = [], []
    for env, n in PER_TASK.items():
        tasks = episodes[env]
        if len(tasks) != TASKS[env]:
            bad.append(f"{env}: {len(tasks)} tasks, expected {TASKS[env]}")
        for t, x in tasks.items():
            if len(x) != n:
                bad.append(f"{env} {t}: {len(x)} episodes, expected {n}")
        x = [v for t in tasks.values() for v in t]
        if not x:
            continue
        m = sum(x) / len(x)
        se = math.sqrt(sum((v - m) ** 2 for v in x)) / len(x)
        means.append(m)
        errors.append(se)
        print(f"{env:<10}{100 * m:>7.2f} ± {100 * se:.2f}  {len(x)} episodes")
    if means:
        total, se = 100 * sum(means) / len(PER_TASK), 100 * math.sqrt(sum(s * s for s in errors)) / len(PER_TASK)
        print(f"{'AVERAGE':<10}{total:>7.2f} ± {se:.2f}  (a missing environment counts as 0 here)")
        shown = json.load(open(os.path.join(a.run, "summary.json"))) if os.path.exists(os.path.join(a.run, "summary.json")) else None
        if shown is None:
            bad.append("no summary.json: the run did not finish")
        else:
            theirs = next((shown[k] for k in ("average_progress", "Final score", "final_score") if k in shown), None)
            if theirs is None:
                bad.append(f"summary.json has no average I know: {list(shown)}")
            elif len(means) == len(PER_TASK) and abs(theirs - total) > 0.01:
                bad.append(f"summary.json says {theirs}, the episodes say {total}")
    print("models", dict(models), "agents", dict(agents), "tokens in/out", *tokens)
    if len(models) > 1 or len(agents) > 1:
        bad.append("more than one model or agent type in one run")
    log = os.path.join(a.run, "eval.log")
    text = open(log, errors="replace").read() if os.path.exists(log) else ""
    if not text and not os.path.exists(log):
        bad.append("no eval.log")
    for word, what in (("Error in task", "crashed episodes"), ("Skipping completed task", "resumed episodes")):
        n = text.count(word)
        if n:
            bad.append(f"{n} {what} in eval.log")
    print(text.count("hov_agent bug"), "bugs of our own agent in eval.log")
    if a.manifest:
        rows = []
        for root, _, files in os.walk(a.run):
            for f in files:
                path = os.path.join(root, f)
                rows.append((os.path.relpath(path, a.run), hashlib.sha256(open(path, "rb").read()).hexdigest()))
        with open(a.manifest, "w") as f:
            f.writelines(f"{h}  {name}\n" for name, h in sorted(rows))
        print(len(rows), "files hashed")
    for b in bad:
        print("PROBLEM", b)
    print("NOT A RESULT" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
