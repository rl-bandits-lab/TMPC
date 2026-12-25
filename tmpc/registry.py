"""Builds a component from configs/<kind>/<name>.yaml."""

import importlib
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = {
    "datasets": "tmpc.data",
    "policies": "tmpc.policies",
    "rewards": "tmpc.evaluators",
    "judges": "tmpc.evaluators",
    "methods": "tmpc.methods",
}
REGISTRY = {}


def register(kind, name):
    def wrap(cls):
        REGISTRY.setdefault(kind, {})[name] = cls
        return cls

    return wrap


def config(kind, name):
    with open(os.path.join(ROOT, "configs", kind, f"{name}.yaml")) as f:
        return yaml.safe_load(f)


def build(kind, name, **overrides):
    importlib.import_module(MODULES[kind])
    cfg = {**config(kind, name), **overrides}
    return REGISTRY[kind][cfg.pop("type")](**cfg)


def names(kind):
    return sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "configs", kind)) if f.endswith(".yaml"))
