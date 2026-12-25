"""TMPC with guidelines as subgoals."""

import random
import re
import statistics

import torch

from tmpc.conversation import render, with_system
from tmpc.embed import Embedder
from tmpc.methods import Method, generate, record, sample, warm_start
from tmpc.registry import register


def proposal_prompt(messages, better, worse):
    turns = [m for m in messages if m["role"] != "system"]
    label = "Request" if len(turns) == 1 else "Conversation"
    return [
        {
            "role": "user",
            "content": (
                f"{label}:\n{render(messages)}\n\nResponse A:\n{better}\n\nResponse B:\n{worse}\n\n"
                "Response A was rated higher than Response B. Write up to five short guidelines, one per line starting "
                'with "- ", that capture what makes A better and would help write an even better response to the '
                "request. Describe qualities, not specific content."
            ),
        }
    ]


def guideline_system(guidelines):
    return "Guidelines:\n" + "\n".join(f"- {g}" for g in guidelines) if guidelines else ""


def parse_guidelines(text):
    lines = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        for line in text.splitlines()
        if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line)
    ]
    return [g for g in lines if len(g) > 10][:20]


def effects(goals, children, ridge):
    """Ridge estimate of each guideline's effect on the reward, with its variance.

    children holds, per conditioned response, the indices of its guidelines and its standardized reward.
    """
    if not goals or not children:
        return torch.zeros(len(goals)), torch.ones(len(goals)) / ridge
    x = torch.zeros(len(children), len(goals))
    for r, (idx, _) in enumerate(children):
        x[r, idx] = 1.0
    y = torch.tensor([z for _, z in children])
    x, y = x - x.mean(0), y - y.mean()
    cov = torch.linalg.inv(x.T @ x + ridge * torch.eye(len(goals)))
    return cov @ x.T @ y, cov.diagonal()


@register("methods", "tmpc")
class TMPC(Method):
    def __init__(self, schedule, guidelines_per_response, pairs, ridge, dedup, embedder, proposal_max_tokens, seed):
        self.schedule = schedule
        self.k = guidelines_per_response
        self.pairs = pairs
        self.ridge = ridge
        self.dedup = dedup
        self.embedder = embedder
        self.proposal_max_tokens = proposal_max_tokens
        self.seed = seed

    def _pairs(self, pool, rng):
        """Pair each of the best responses with a random one from the lower half."""
        ranked = sorted(pool, key=lambda g: -g["score"])
        lower = ranked[len(ranked) // 2 :]
        return [
            (ranked[k]["text"], rng.choice(lower)["text"]) for k in range(min(self.pairs, len(ranked) - len(lower)))
        ]

    def _propose(self, examples, pools, states, policy, embed, rng, aux, rnd):
        """Hindsight subgoal identification: write guidelines from contrasts and keep the new ones."""
        jobs = [(i, a, b) for i, pool in enumerate(pools) for a, b in self._pairs(pool, rng)]
        outputs = policy.generate(
            [with_system(proposal_prompt(examples[i]["messages"], a, b), policy.system) for i, a, b in jobs],
            max_tokens=self.proposal_max_tokens,
        )
        proposals = [[] for _ in examples]
        for (i, _, _), o in zip(jobs, outputs):
            proposals[i] += parse_guidelines(o["text"])
            aux[i][rnd] = aux[i].get(rnd, 0) + o["tokens"]
        emb = embed([g for p in proposals for g in p])
        pos = 0
        for state, p in zip(states, proposals):
            for g, e in zip(p, emb[pos : pos + len(p)]):
                if not len(state["emb"]) or (state["emb"] @ e).max() < self.dedup:
                    state["goals"].append(g)
                    state["emb"] = torch.cat([state["emb"], e[None]])
            pos += len(p)

    def _allocate(self, state, n, first, rng):
        """Choose the guidelines of each new response: at random first, then by Thompson sampling."""
        mean, var = effects(state["goals"], state["children"], self.ridge)
        k = min(self.k, len(state["goals"]))
        if first:
            return [rng.sample(range(len(state["goals"])), k) for _ in range(n)]
        return [(mean + var.sqrt() * torch.randn(len(mean))).argsort(descending=True)[:k].tolist() for _ in range(n)]

    def run(self, examples, policy, reward, init=None):
        rng = random.Random(self.seed)
        torch.manual_seed(self.seed)
        embed = Embedder(**self.embedder)
        pools = warm_start(examples, init, self.schedule[0]) or sample(policy, reward, examples, self.schedule[0])
        states = [
            {"goals": [], "emb": torch.zeros(0, embed.model.config.hidden_size), "children": []} for _ in examples
        ]
        aux = [{} for _ in examples]
        for rnd, n in enumerate(self.schedule[1:], 1):
            self._propose(examples, pools, states, policy, embed, rng, aux, rnd)
            jobs = []
            for e, state in zip(examples, states):
                for idx in self._allocate(state, n, rnd == 1, rng):
                    goals = [state["goals"][k] for k in idx]
                    conversation = with_system(e["messages"], policy.system, guideline_system(goals))
                    jobs.append((e, conversation, {"round": rnd, "guidelines": goals, "goal_idx": idx}))
            out = generate(policy, reward, jobs)
            for i, (pool, state) in enumerate(zip(pools, states)):
                base = [g["score"] for g in pool if g["round"] == 0]
                mean, sd = statistics.mean(base), statistics.pstdev(base) or 1.0
                for g in out[i * n : (i + 1) * n]:
                    state["children"].append((g["goal_idx"], (g["score"] - mean) / sd))
                    pool.append(g)
        return [record(e, pool, a, guidelines=s["goals"]) for e, pool, a, s in zip(examples, pools, aux, states)]
