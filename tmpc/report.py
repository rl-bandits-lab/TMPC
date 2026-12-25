"""Statistics of stored runs at equal numbers of generations."""

import statistics


def se(xs):
    return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0


def scored(generations):
    return [g for g in generations if g["score"] is not None]


def best_at(record, n):
    return max(scored(record["generations"][:n]), key=lambda g: g["score"])


def budgets(record):
    sizes, total = {}, 0
    for g in record["generations"]:
        sizes[g["round"]] = sizes.get(g["round"], 0) + 1
    out = []
    for r in sorted(sizes):
        total += sizes[r]
        out.append(total)
    return out


def tokens_at(record, n):
    last = record["generations"][n - 1]["round"]
    aux = sum(t for r, t in record.get("aux_tokens", {}).items() if int(r) <= last)
    return sum(g["tokens"] for g in record["generations"][:n]) + aux


def curve(method, baseline):
    ids = [i for i in method if i in baseline]
    rows = []
    for n in budgets(method[ids[0]]):
        if any(len(baseline[i]["generations"]) < n for i in ids):
            continue
        d = [best_at(method[i], n)["score"] - best_at(baseline[i], n)["score"] for i in ids]
        ratio = sum(tokens_at(method[i], n) for i in ids) / sum(tokens_at(baseline[i], n) for i in ids)
        rows.append(
            {
                "n": n,
                "method": statistics.mean(best_at(method[i], n)["score"] for i in ids),
                "baseline": statistics.mean(best_at(baseline[i], n)["score"] for i in ids),
                "diff": statistics.mean(d),
                "se": se(d),
                "wins": sum(x > 0 for x in d),
                "ties": sum(x == 0 for x in d),
                "losses": sum(x < 0 for x in d),
                "token_ratio": ratio,
            }
        )
    return rows


def win_rate(prefs):
    return {
        "win_rate": statistics.mean(prefs),
        "se": se(prefs),
        "wins": sum(p > 0.5 for p in prefs),
        "ties": sum(p == 0.5 for p in prefs),
        "losses": sum(p < 0.5 for p in prefs),
        "n": len(prefs),
    }


def points(run):
    records = list(run.values())
    sizes = budgets(records[0])
    sizes = range(1, sizes[0] + 1) if len(sizes) == 1 else sizes
    return [
        {
            "n": n,
            "score": statistics.mean(best_at(r, n)["score"] for r in records),
            "tokens": statistics.mean(tokens_at(r, n) for r in records),
        }
        for n in sizes
    ]


def summary(runs, reference, prefs=None, judge=None):
    others = {m: r for m, r in runs.items() if m != reference}
    return {
        "examples": len(runs[reference]),
        "curves": {m: points(r) for m, r in runs.items()},
        "versus": {m: curve(r, runs[reference])[-1] for m, r in others.items()},
        "judge": {**{k: judge[k] for k in ("method", "against", "budget")}, **win_rate(prefs)} if prefs else None,
    }
