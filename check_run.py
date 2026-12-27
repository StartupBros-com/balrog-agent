#!/usr/bin/env python3
"""Check a finished `eval.py` run before it is called a result.

  python check_run.py <run folder> --events <trace folder>/events.log [--manifest SHA256SUMS] [--smoke]

Recomputes every average from the episode files, and exits 1 if an episode is
missing, crashed, resumed, repeated or was played without the model. BALROG
leaves crashed episodes out of its average without saying so, which is why this
exists. It also overwrites parts of its own eval.log, so crashes, resumes and
refused calls are read from the event file our agent writes. Bugs of our own
agent are counted too: each cost the episode a move or a plan, so they lower
the score and do not void it.

A run of the fixed script (model `none`) passes only if no model was called.
`--smoke` expects final.sh's one episode per task, and says so: such a run is never a result.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

from hov_agent.plain import PLAIN

PER_TASK = {"nle": 5, "minihack": 5, "babyai": 10, "crafter": 10, "babaisai": 3, "textworld": 10}
MAX_REFUSED = 0.01  # share of model calls that may come back refused before the model was not really playing
TASKS = {"nle": 1, "minihack": 8, "babyai": 5, "crafter": 1, "babaisai": 40, "textworld": 3}


def check_events(path, models, tokens):
    """Problems the episode files cannot show, from the file every worker of our agent appends to."""
    if not path or not os.path.exists(path):
        return ["no event file: crashes, resumes and refused calls cannot be ruled out"]
    events = [json.loads(line) for line in open(path)]
    n = Counter(e["event"] for e in events)
    starts = [e for e in events if e["event"] == "start"]
    print(f"{n['answer']} model answers, {n['refused']} refused, {n['bug']} bugs of our own agent, reasoning {sorted({str(e['thinking']) for e in starts})}")
    bad = []
    logged = [sum(e.get(k, 0) for e in events) for k in ("tin", "tout")]
    if logged != tokens:
        bad.append(f"the event file has {logged} tokens in and out, the episodes {tokens}: it is not the whole record of this run")
    if len({e["run"] for e in starts}) != 1:
        bad.append(f"{len({e['run'] for e in starts})} separate starts of eval.py: the run was resumed")
    if len({e["thinking"] for e in starts}) > 1 or {e["model"] for e in starts} != set(models):
        bad.append("the workers did not all use one model at one reasoning level")
    # what the stock agent plays, and to which step, is the commit's choice; the script (model `none`) plays all with tools
    played = [e for e in events if e["event"] == "episode"]
    plain = PLAIN if set(models) != {"none"} else {}
    wrong = sorted({e["game"] for e in played if e["plain"] != plain.get(e["game"], 0)})
    if not played or wrong:
        bad.append(f"plain agent or tools not as this commit says: {', '.join(wrong) or 'no episode was recorded'}")
    if n["failed"]:
        bad.append(f"{n['failed']} episodes failed for want of a model answer")
    if n["refused"] > MAX_REFUSED * (n["answer"] + n["refused"]):
        bad.append(f"{n['refused']} of {n['answer'] + n['refused']} model calls were refused")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--events", help="events.log from the run's trace folder")
    p.add_argument("--manifest", help="write the sha256 of every file of the run here")
    p.add_argument("--smoke", action="store_true", help="one episode per task, to test final.sh")
    a = p.parse_args()
    per_task = dict.fromkeys(PER_TASK, 1) if a.smoke else PER_TASK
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
                    scripted = e["client"]["model_id"] == "none"
                    if scripted == bool(e["output_tokens"]):
                        bad.append(f"{'a model call' if scripted else 'no model call'} in {path}")
                    tokens[0] += e["input_tokens"]
                    tokens[1] += e["output_tokens"]
                    csv_path = path[:-5] + ".csv"
                    if not os.path.exists(csv_path) or sum(1 for _ in open(csv_path, errors="replace")) < 2:
                        bad.append(f"empty trajectory: {path}")
    means, errors = [], []
    for env, n in per_task.items():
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
    if set(agents) != {"custom"}:
        bad.append(f"not our agent: {dict(agents)}")
    for (env, task, seed), n in seeds.items():
        if n > 1:
            bad.append(f"{env} {task}: seed {seed} was played {n} times")
    log = os.path.join(a.run, "eval.log")
    text = open(log, errors="replace").read() if os.path.exists(log) else ""
    if not text and not os.path.exists(log):
        bad.append("no eval.log")
    for word, what in (("Error in task", "crashed episodes"), ("Skipping completed task", "resumed episodes")):
        n = text.count(word)
        if n:
            bad.append(f"{n} {what} in eval.log")
    bad += check_events(a.events, models, tokens)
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
    print("NOT A RESULT" if bad else "SMOKE OK, not a result" if a.smoke else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
