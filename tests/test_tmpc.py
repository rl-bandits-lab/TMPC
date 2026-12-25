import glob
import importlib
import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from tmpc import report
from tmpc.conversation import render, with_system
from tmpc.data import head, stratify
from tmpc.data.helpsteer3 import HelpSteer3
from tmpc.evaluators.llm_judge import LLMJudge, verdict
from tmpc.judge import judge_pairs, mean_rewards
from tmpc.methods import bon, tmpc, tmpc_segment
from tmpc.registry import MODULES, REGISTRY, ROOT, config, names

USER = [{"role": "user", "content": "q"}]


class FakePolicy:
    system = "You are a helpful assistant."

    def reply(self, c):
        if c[-1]["content"].startswith("Request"):
            return "- be specific about the details\n- use a clear structure here\nnoise"
        if c[0]["content"] == tmpc_segment.INSTRUCTION:
            return "answer with 7 points. Second sentence. Third one."
        return f"answer with {c[0]['content'].count('- ')} guidelines"

    def generate(self, conversations, n=1, **sampling):
        out = [[{"text": self.reply(c), "tokens": 5}] * n for c in conversations]
        return out if n > 1 else [o[0] for o in out]


class FakeReward:
    def score(self, conversations, responses):
        return [float(r.split()[2]) if r.startswith("answer") else 0.0 for r in responses]


class FakeEmbedder:
    def __init__(self, **kwargs):
        self.model = type("M", (), {"config": type("C", (), {"hidden_size": 8})})()

    def __call__(self, texts):
        return (
            torch.nn.functional.normalize(torch.stack([torch.eye(8)[sum(map(ord, t)) % 8] for t in texts]), dim=-1)
            if texts
            else torch.zeros(0, 8)
        )


def test_conversation():
    assert with_system(USER, "d")[0] == {"role": "system", "content": "d"}
    assert with_system([{"role": "system", "content": "s"}] + USER, "d", "x")[0]["content"] == "s\n\nx"
    assert render(USER) == "q"
    assert render(USER + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]).count("[user]") == 2


def test_helpsteer3(monkeypatch):
    rows = [
        {
            "domain": "general",
            "language": "english",
            "context": USER,
            "response1": "x",
            "response2": "y",
            "overall_preference": -2,
        },
        {
            "domain": "general",
            "language": "english",
            "context": USER,
            "response1": "x",
            "response2": "z",
            "overall_preference": 0,
        },
    ]
    other = [{**rows[0], "context": [{"role": "user", "content": "other"}]}]
    data = HelpSteer3(["general"], "english", 100, 1)
    monkeypatch.setattr(data, "_rows", lambda split: rows if split == "test" else rows + other)
    assert len(data.examples("test")) == 1
    assert [e["messages"] for e in data.examples("dev")] == [other[0]["context"]]
    pairs = data.preference_pairs("test")
    assert len(pairs) == 1 and pairs[0]["label"] == 1.0


def test_bon():
    out = bon.BestOfN(3).run([{"id": "a", "messages": USER}], FakePolicy(), FakeReward())
    assert len(out[0]["generations"]) == 3 and out[0]["aux_tokens"] == {}


def test_tmpc(monkeypatch):
    monkeypatch.setattr(tmpc, "Embedder", FakeEmbedder)
    method = tmpc.TMPC([4, 2, 2], 2, 2, 1.0, 0.99, {}, 10, 0)
    init = {"a": [{"text": "answer with 0 guidelines", "score": float(s), "tokens": 5} for s in range(4)]}
    out = method.run([{"id": "a", "messages": USER}], FakePolicy(), FakeReward(), init)[0]
    assert [g["round"] for g in out["generations"]] == [0, 0, 0, 0, 1, 1, 2, 2]
    assert set(out["aux_tokens"]) == {1, 2} and len(out["guidelines"]) == 2
    assert all(len(g["guidelines"]) == 2 and g["score"] == 2.0 for g in out["generations"][4:])


def test_tmpc_segment():
    init = {
        "a": [
            {"text": f"answer with {s} points. More here. And here.", "score": float(s), "tokens": 5} for s in range(4)
        ]
    }
    method = tmpc_segment.TMPCSegment([4, 2, 2], 3, "en_core_web_sm", 0)
    out = method.run([{"id": "a", "messages": USER}], FakePolicy(), FakeReward(), init)[0]
    assert [g["round"] for g in out["generations"]] == [0, 0, 0, 0, 1, 1, 2, 2]
    assert out["generations"][-1]["score"] == 7.0
    context = method._context(USER, [{"text": "x"}], [[["A."], [], ["C."]]], __import__("random").Random(0))
    assert context[1]["content"].endswith("(mixed, based on 1/1 candidates) A. <Complete it> <Complete it>")


def test_stratify():
    items = [{"meta": {"domain": d}} for d in ["general"] * 10 + ["stem"] * 3]
    picked = stratify(items, 8, 0)
    assert sum(x["meta"]["domain"] == "general" for x in picked) == 4 and len(picked) == 7
    assert len(stratify([{"meta": {}}] * 10, 4, 0)) == 4


def test_effects_recover_signs():
    children = [([0], 1.0), ([1], -1.0), ([0], 1.0), ([1], -1.0)]
    mean, var = tmpc.effects(["good", "bad"], children, 1.0)
    assert mean[0] > 0 > mean[1] and (var > 0).all()


def test_parse_guidelines():
    assert tmpc.parse_guidelines("intro\n- first guideline here\n2. second guideline here\n- x") == [
        "first guideline here",
        "second guideline here",
    ]


def test_judge_parsing():
    assert verdict("... [[A]]") == 1.0 and verdict("[[A]] then [[C]]") == 0.5 and verdict("none") is None
    prefs = LLMJudge.prefer_from(
        None,
        [
            {"forward": "[[A]]", "backward": "[[B]]"},
            {"forward": "[[A]]", "backward": "[[A]]"},
            {"forward": "", "backward": ""},
        ],
    )
    assert prefs == [1.0, 0.5, 0.5]


def test_report():
    method = {
        "a": {
            "generations": [{"score": s, "round": r, "tokens": 1} for s, r in ((1, 0), (2, 0), (5, 1), (3, 1))],
            "aux_tokens": {"1": 2},
        }
    }
    base = {"a": {"generations": [{"score": s, "round": 0, "tokens": 1} for s in (1, 2, 3, 4, 0)], "aux_tokens": {}}}
    method["a"]["generations"].append({"score": None, "round": 1, "tokens": 1})
    rows = report.curve(method, base)
    assert [r["n"] for r in rows] == [2, 5] and rows[1]["diff"] == 1.0 and rows[1]["token_ratio"] == 1.4


@pytest.mark.parametrize("kind", sorted(MODULES))
def test_configs_are_registered(kind):
    importlib.import_module(MODULES[kind])
    for name in names(kind):
        cfg = config(kind, name)
        extra = (
            {"system": "", "max_tokens": 1, "temperature": 0.0, "top_p": 1.0, "gpu_memory_utilization": 0.5}
            if kind == "policies"
            else {}
        )
        inspect.signature(REGISTRY[kind][cfg.pop("type")]).bind(**cfg, **extra)


def test_mean_rewards():
    def run(*s):
        return {"a": {"generations": [{"score": x, "round": 0} for x in s]}}

    runs = {"tmpc": run(9, 9), "bon": run(1, 3, 2), "short": run(5)}
    assert mean_rewards(runs, 2, ["a"]) == {"tmpc@2": 9, "bon@2": 3, "short@1": 5}


def test_experiments_are_valid():
    from tmpc import experiment

    for path in glob.glob(os.path.join(ROOT, "configs", "experiments", "*.yaml")):
        exp = experiment.load(path)
        assert experiment.methods(exp)[0] == exp["init"] and len(experiment.settings(exp)) >= 1
        for kind in ("datasets", "policies", "rewards", "methods"):
            assert set(exp[kind]) <= set(names(kind))
        assert exp["judge"]["evaluator"] in names("judges") and set(exp["judge"]["datasets"]) <= set(exp["datasets"])
        assert {exp["judge"]["method"], exp["judge"]["against"]} <= set(exp["methods"])


def test_status_and_lock(tmp_path, monkeypatch):
    from tmpc import experiment, io

    monkeypatch.setattr(io, "OUTPUTS", str(tmp_path))
    exp = experiment.load(os.path.join(ROOT, "configs", "experiments", "smoke.yaml"))
    setting = experiment.settings(exp)[0]
    assert experiment.status(exp, setting, "bon") == "todo"
    io.write_json(io.config_path(setting, "bon"), experiment.identity(exp, setting, "bon"))
    io.write_jsonl(io.generations_path(setting, "bon"), [{"id": "a"}])
    assert experiment.status(exp, setting, "bon") == "done" and set(io.load_run(setting, "bon")) == {"a"}
    exp["generation"] = {**exp["generation"], "temperature": 1.0}
    assert experiment.status(exp, setting, "bon") == "conflict"
    with io.lock(setting, "tmpc") as first, io.lock(setting, "tmpc") as second:
        assert first and not second


def test_head():
    items = [{"meta": {"domain": d}, "i": i} for i, d in enumerate(["g", "g", "s", "g", "s", "s"])]
    assert [x["i"] for x in head(items, 4)] == [0, 1, 2, 4]
    assert len(head([{"meta": {}}] * 10, 4)) == 4


def test_judge_rejects_another_model():
    reply = SimpleNamespace(model="b", choices=[SimpleNamespace(message=SimpleNamespace(content="[[A]]"))])
    judge = SimpleNamespace(
        model="a",
        temperature=0,
        max_tokens=1,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: reply))),
    )
    with pytest.raises(RuntimeError):
        LLMJudge._ask(judge, (USER, "x", "y"))
    judge.model = "b"
    assert LLMJudge._ask(judge, (USER, "x", "y")) == "[[A]]"


def test_summary():
    def gen(score, rnd):
        return {"score": score, "tokens": 10, "round": rnd}

    runs = {
        "bon": {"a": {"generations": [gen(1, 0), gen(3, 0), gen(2, 0)]}},
        "tmpc": {"a": {"generations": [gen(1, 0), gen(4, 1)], "aux_tokens": {"1": 5}}},
    }
    out = report.summary(runs, "bon", [1.0, 0.5, 0.0, 1.0], {"method": "tmpc", "against": "bon", "budget": 2})
    assert [p["score"] for p in out["curves"]["bon"]] == [1, 3, 3]
    assert [(p["n"], p["score"], p["tokens"]) for p in out["curves"]["tmpc"]] == [(1, 1, 10), (2, 4, 25)]
    assert out["versus"]["tmpc"]["diff"] == 1 and out["judge"]["wins"] == 2 and out["judge"]["n"] == 4


def test_identical_answers_tie():
    judge = LLMJudge.__new__(LLMJudge)
    judge.workers, judge._ask = 1, lambda job: "[[A]]" if job[1] == "good" else "[[B]]"
    examples = [{"id": i, "messages": USER, "meta": {}} for i in "ab"]
    assert [r["pref"] for r in judge_pairs(judge, examples, ["good", "same"], ["bad", "same"])] == [1.0, 0.5]
