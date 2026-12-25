"""Datasets: prompts and, where available, labeled preference pairs."""

import hashlib
import json
import random


class Dataset:
    """examples returns prompts; preference_pairs returns two responses and a label, 1 if a is preferred."""

    def examples(self, split):
        raise NotImplementedError

    def preference_pairs(self, split):
        raise NotImplementedError(f"{type(self).__name__} has no human preference labels")


def example_id(messages):
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]


def head(items, total):
    """First items, evenly across domains."""
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(item["meta"].get("domain", "all"), []).append(i)
    keep = {i for idx in groups.values() for i in idx[: total // len(groups)]}
    return [x for i, x in enumerate(items) if i in keep]


def stratify(items, total, seed):
    """Random items, evenly across domains."""
    groups = {}
    for item in items:
        groups.setdefault(item["meta"].get("domain", "all"), []).append(item)
    rng, k = random.Random(seed), total // len(groups)
    return [x for d in sorted(groups) for x in rng.sample(groups[d], min(k, len(groups[d])))]


from tmpc.data import alpacaeval, helpsteer3, ultrafeedback  # noqa: E402,F401
