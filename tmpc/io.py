"""Paths under outputs/, JSON files and the lock of a run."""

import contextlib
import fcntl
import json
import os
from typing import NamedTuple

from tmpc.registry import ROOT

OUTPUTS = os.path.join(ROOT, "outputs")


class Setting(NamedTuple):
    dataset: str
    split: str
    limit: int | None
    policy: str
    reward: str

    def dir(self, kind):
        data = f"{self.dataset}-{self.split}" + (f"-first{self.limit}" if self.limit else "")
        return os.path.join(OUTPUTS, kind, data, self.policy, self.reward)

    def run_dir(self, method):
        return os.path.join(self.dir("runs"), method)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def generations_path(setting, method):
    return os.path.join(setting.run_dir(method), "generations.jsonl")


def config_path(setting, method):
    return os.path.join(setting.run_dir(method), "config.json")


def load_run(setting, method):
    path = generations_path(setting, method)
    return {r["id"]: r for r in read_jsonl(path)} if os.path.exists(path) else {}


@contextlib.contextmanager
def lock(setting, method):
    os.makedirs(setting.run_dir(method), exist_ok=True)
    with open(os.path.join(setting.run_dir(method), ".lock"), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
