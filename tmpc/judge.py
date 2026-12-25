"""Pairwise LLM judgment of a method against a baseline."""

import argparse
import functools
import os
import statistics

from tmpc import experiment, io, report
from tmpc.data import stratify
from tmpc.registry import build


def mean_rewards(runs, budget, ids):
    return {
        f"{m}@{min(budget, max(len(r[i]['generations']) for i in ids))}": statistics.mean(
            report.best_at(r[i], budget)["score"] for i in ids
        )
        for m, r in runs.items()
    }


def judgments_path(setting, cfg):
    return os.path.join(
        setting.dir("judgments"),
        f"{cfg['method']}_vs_{cfg['against']}_n{cfg['budget']}_"
        f"{cfg['evaluator']}_s{cfg['sample']}_seed{cfg['seed']}.jsonl",
    )


def judge_pairs(evaluator, examples, a, b):
    rows = [
        {"id": e["id"], "domain": e["meta"].get("domain"), "a": x, "b": y, "pref": 0.5}
        for e, x, y in zip(examples, a, b, strict=True)
    ]
    asked = [(e["messages"], r) for e, r in zip(examples, rows) if r["a"] != r["b"]]
    texts = evaluator.judge([m for m, _ in asked], [r["a"] for _, r in asked], [r["b"] for _, r in asked])
    for (_, r), t, p in zip(asked, texts, evaluator.prefer_from(texts)):
        r.update(pref=p, **t)
    return rows


def judge_setting(setting, exp, cfg, evaluator):
    pool = experiment.examples(exp, setting.dataset)
    runs = {m: io.load_run(setting, m) for m in experiment.methods(exp)}
    runs = {m: r for m, r in runs.items() if all(e["id"] in r for e in pool)}
    if cfg["method"] not in runs:
        print(f"{setting}: {cfg['method']} has not finished, skipped")
        return
    ids = [e["id"] for e in pool]
    budget = cfg["budget"]
    against = cfg["against"]
    print(
        f"\n== {setting.dataset}-{setting.split} / {setting.policy} / {setting.reward}, mean reward @{budget}: "
        + ", ".join(f"{m} {s:.3f}" for m, s in sorted(mean_rewards(runs, budget, ids).items(), key=lambda x: -x[1]))
    )
    if against not in runs:
        print(f"{against} has not finished, skipped")
        return
    examples = stratify(pool, cfg["sample"], cfg["seed"])
    path = judgments_path(setting, cfg)
    if os.path.exists(path):
        rows = io.read_jsonl(path)
    else:
        a = [report.best_at(runs[cfg["method"]][e["id"]], budget)["text"] for e in examples]
        b = [report.best_at(runs[against][e["id"]], budget)["text"] for e in examples]
        rows = judge_pairs(evaluator(), examples, a, b)
        io.write_jsonl(path, rows)
    for name, subset in [("all", rows)] + [
        (d, [r for r in rows if r["domain"] == d]) for d in sorted({r["domain"] for r in rows if r["domain"]})
    ]:
        r = report.win_rate([x["pref"] for x in subset])
        print(
            f"  {cfg['method']} vs {against} by {cfg['evaluator']} ({name}): win rate {r['win_rate']:.3f} "
            f"({r['se']:.3f}), w/t/l {r['wins']}/{r['ties']}/{r['losses']} over {r['n']}"
        )


def main():
    parser = argparse.ArgumentParser(
        prog="python -m tmpc.judge", description="Pairwise LLM judgment of a method against a baseline, per setting"
    )
    parser.add_argument("experiment", help="configs/experiments/<name>.yaml; its judge section gives the defaults")
    parser.add_argument("--evaluator")
    parser.add_argument("--method")
    parser.add_argument("--against", help="the baseline method")
    parser.add_argument("--datasets", nargs="+", help="judge only these datasets of the experiment")
    parser.add_argument("--budget", type=int, help="generations per example; a method with fewer uses all of its own")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    exp = experiment.load(args.experiment)
    cfg = {**exp["judge"], **{k: v for k, v in vars(args).items() if k != "experiment" and v is not None}}
    evaluator = functools.cache(lambda: build("judges", cfg["evaluator"]))
    if {cfg["method"], cfg["against"]} - set(exp["methods"]) or set(cfg["datasets"]) - set(exp["datasets"]):
        raise ValueError("the judged methods and datasets must belong to the experiment")
    for setting in experiment.settings(exp):
        if setting.dataset in cfg["datasets"]:
            judge_setting(setting, exp, cfg, evaluator)


if __name__ == "__main__":
    main()
