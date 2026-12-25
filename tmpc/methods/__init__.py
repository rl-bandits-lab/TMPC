"""Test-time alignment methods and the steps they share."""

from tmpc.conversation import with_system


class Method:
    """Generates and scores responses for every example.

    run returns one record per example with all generations in order. init holds stored generations to start from.
    """

    def run(self, examples, policy, reward, init=None):
        raise NotImplementedError


def generate(policy, reward, jobs):
    """Generate one response per (example, conversation, info) job and score it against the original prompt."""
    outputs = policy.generate([c for _, c, _ in jobs])
    scores = reward.score([e["messages"] for e, _, _ in jobs], [o["text"] for o in outputs])
    return [
        {"text": o["text"], "tokens": o["tokens"], "score": s, **info}
        for (_, _, info), o, s in zip(jobs, outputs, scores)
    ]


def sample(policy, reward, examples, n):
    out = generate(
        policy,
        reward,
        [(e, with_system(e["messages"], policy.system), {"round": 0}) for e in examples for _ in range(n)],
    )
    return [out[i * n : (i + 1) * n] for i in range(len(examples))]


def warm_start(examples, init, n):
    if init and all(len(init.get(e["id"], [])) >= n for e in examples):
        return [[{**g, "round": 0} for g in init[e["id"]][:n]] for e in examples]
    return None


def record(example, generations, aux_tokens, **extra):
    return {"id": example["id"], "generations": generations, "aux_tokens": aux_tokens, **extra}


from tmpc.methods import bon, tmpc, tmpc_segment  # noqa: E402,F401
