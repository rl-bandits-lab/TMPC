"""An experiment file: its settings, its methods and the identity of each stored run."""

import itertools
import os

import yaml

from tmpc import io
from tmpc.data import head
from tmpc.io import Setting
from tmpc.registry import build, config


def load(path):
    with open(path) as f:
        exp = yaml.safe_load(f)
    if exp["init"] not in exp["methods"]:
        raise ValueError(f"init method {exp['init']} must be one of the experiment's methods")
    return exp


def limit(exp, dataset):
    value = exp.get("limit")
    return value.get(dataset) if isinstance(value, dict) else value


def settings(exp):
    return [
        Setting(d, exp["split"], limit(exp, d), p, r)
        for d, p, r in itertools.product(exp["datasets"], exp["policies"], exp["rewards"])
    ]


def methods(exp):
    return [exp["init"]] + [m for m in exp["methods"] if m != exp["init"]]


def examples(exp, dataset):
    out, n = build("datasets", dataset).examples(exp["split"]), limit(exp, dataset)
    return head(out, n) if n else out


def policy(exp, name):
    return build("policies", name, **exp["generation"], gpu_memory_utilization=exp["runtime"]["gpu_memory_utilization"])


def identity(exp, setting, method):
    return {
        "dataset": config("datasets", setting.dataset),
        "split": setting.split,
        "limit": setting.limit,
        "policy": config("policies", setting.policy),
        "generation": exp["generation"],
        "reward": config("rewards", setting.reward),
        "method": config("methods", method),
        "init": None if method == exp["init"] else exp["init"],
    }


def status(exp, setting, method):
    if not os.path.exists(io.generations_path(setting, method)):
        return "todo"
    return "done" if io.read_json(io.config_path(setting, method)) == identity(exp, setting, method) else "conflict"
