"""Command line: sweep, run, report, summarize and validate."""

import argparse
import os
import statistics
import subprocess
import sys

from tmpc import experiment, io, judge, report
from tmpc.data import stratify
from tmpc.io import Setting
from tmpc.registry import build, names


def cmd_run(args):
    exp = experiment.load(args.experiment)
    setting = Setting(args.dataset, exp["split"], experiment.limit(exp, args.dataset), args.policy, args.reward)
    init = None
    if args.method != exp["init"]:
        if experiment.status(exp, setting, exp["init"]) != "done":
            raise RuntimeError(f"{exp['init']} has not run with this configuration")
        init = {i: r["generations"] for i, r in io.load_run(setting, exp["init"]).items()}
    policy, reward = experiment.policy(exp, args.policy), build("rewards", args.reward)
    records = build("methods", args.method).run(experiment.examples(exp, args.dataset), policy, reward, init)
    io.write_json(io.config_path(setting, args.method), experiment.identity(exp, setting, args.method))
    io.write_jsonl(io.generations_path(setting, args.method), records)
    print(f"wrote {len(records)} examples to {io.generations_path(setting, args.method)}")


def sweep_one(args, exp, setting, method, env):
    tag = f"{setting.dataset}-{setting.split}/{setting.policy}/{setting.reward}/{method}"
    state = experiment.status(exp, setting, method)
    if state != "todo" or args.dry_run:
        note = {
            "conflict": ": a run with another configuration is stored here; delete it to rerun",
            "todo": ": would run",
        }.get(state, "")
        print(f"{tag}: {state}{note}", flush=True)
        return state == "done" or (args.dry_run and state == "todo")
    with io.lock(setting, method) as mine:
        if not mine:
            print(f"{tag}: running in another process", flush=True)
            return False
        if experiment.status(exp, setting, method) == "done":
            return True
        log = os.path.join(setting.run_dir(method), "log.txt")
        print(f"{tag}: running on GPU {exp['runtime']['gpu']}, log {log}", flush=True)
        command = [
            sys.executable,
            "-m",
            "tmpc",
            "run",
            args.experiment,
            "--dataset",
            setting.dataset,
            "--policy",
            setting.policy,
            "--reward",
            setting.reward,
            "--method",
            method,
        ]
        with open(log, "a") as f:
            code = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{tag}: {'failed with exit code ' + str(code) if code else 'done'}", flush=True)
    return code == 0


def cmd_sweep(args):
    exp = experiment.load(args.experiment)
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(exp["runtime"]["gpu"]),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    for setting in experiment.settings(exp):
        for method in experiment.methods(exp):
            if not sweep_one(args, exp, setting, method, env) and method == exp["init"]:
                print(f"skipping the other methods of this setting until {method} is done", flush=True)
                break


def cmd_report(args):
    exp = experiment.load(args.experiment)
    reference = args.baseline or exp["init"]
    for setting in experiment.settings(exp):
        baseline = io.load_run(setting, reference)
        if not baseline:
            continue
        print(f"\n== {setting.dataset}-{setting.split} / {setting.policy} / {setting.reward}")
        for method in experiment.methods(exp):
            runs = io.load_run(setting, method)
            if method == reference or not runs:
                continue
            print(f"{method} vs {reference} ({len(set(runs) & set(baseline))} examples)")
            for r in report.curve(runs, baseline):
                print(
                    f"  @{r['n']:3d} {r['method']:.3f} vs {r['baseline']:.3f}  diff {r['diff']:+.3f} ({r['se']:.3f})  "
                    f"w/t/l {r['wins']}/{r['ties']}/{r['losses']}  tokens x{r['token_ratio']:.2f}"
                )


def cmd_summarize(args):
    exp, rows = experiment.load(args.experiment), []
    for setting in experiment.settings(exp):
        runs = {m: r for m in experiment.methods(exp) + args.extra if (r := io.load_run(setting, m))}
        if exp["init"] not in runs:
            continue
        path = judge.judgments_path(setting, exp["judge"])
        prefs = [r["pref"] for r in io.read_jsonl(path)] if os.path.exists(path) else None
        rows.append(
            {
                "dataset": setting.dataset,
                "policy": setting.policy,
                "reward": setting.reward,
                **report.summary(runs, exp["init"], prefs, exp["judge"]),
            }
        )
    io.write_json(args.out, rows)
    print(f"wrote {len(rows)} settings to {args.out}")


def cmd_validate(args):
    kind, name = args.evaluator.split("/")
    pairs = build("datasets", args.dataset).preference_pairs(args.split)
    pairs = stratify(pairs, args.sample, args.seed) if args.sample else pairs
    prefs = build(kind, name).prefer([p["messages"] for p in pairs], [p["a"] for p in pairs], [p["b"] for p in pairs])
    hits = [0.5 if p == 0.5 else float((p > 0.5) == bool(x["label"])) for p, x in zip(prefs, pairs)]
    io.write_jsonl(
        os.path.join(io.OUTPUTS, "validation", f"{args.dataset}-{args.split}", f"{kind}-{name}.jsonl"),
        [
            {"id": x["id"], "label": x["label"], "pref": p, "domain": x["meta"].get("domain")}
            for x, p in zip(pairs, prefs)
        ],
    )
    print(
        f"{args.evaluator} agreement with human preference on {args.dataset}-{args.split}: "
        f"{statistics.mean(hits):.3f} ({report.se(hits):.3f}) over {len(hits)} pairs"
    )
    for domain in sorted({x["meta"].get("domain") for x in pairs}):
        h = [v for v, x in zip(hits, pairs) if x["meta"].get("domain") == domain]
        print(f"  {domain}: {statistics.mean(h):.3f} over {len(h)}")


def main():
    parser = argparse.ArgumentParser(prog="python -m tmpc")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sweep", help="Run every setting and method of an experiment that is not stored yet")
    p.add_argument("experiment", help="configs/experiments/<name>.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("run", help="Run one method on one setting (called by sweep on the experiment's GPU)")
    p.add_argument("experiment")
    p.add_argument("--dataset", required=True, choices=names("datasets"))
    p.add_argument("--policy", required=True, choices=names("policies"))
    p.add_argument("--reward", required=True, choices=names("rewards"))
    p.add_argument("--method", required=True, choices=names("methods"))
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="Rewards against a baseline at equal budgets, per setting")
    p.add_argument("experiment")
    p.add_argument("--baseline", help="defaults to the experiment's init method")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("summarize", help="Reward curves and judge outcomes of an experiment, as one JSON file")
    p.add_argument("experiment")
    p.add_argument("--out", default=os.path.join(io.OUTPUTS, "main.json"))
    p.add_argument("--extra", nargs="+", default=[], help="stored methods that are not part of the experiment")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("validate", help="Agreement of an evaluator with human preference labels")
    p.add_argument("--dataset", required=True, choices=names("datasets"))
    p.add_argument("--split", required=True, choices=["dev", "test"])
    p.add_argument("--evaluator", required=True, help="rewards/<name> or judges/<name>")
    p.add_argument("--sample", type=int, help="pairs to use, split evenly across domains")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_validate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
